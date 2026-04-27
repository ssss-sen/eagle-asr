import copy
import json
import time

import torch
import torch.nn as nn
from transformers import AutoTokenizer
import os

from modeling_whisper import WhisperModel, WhisperForConditionalGeneration
from transformers import WhisperTokenizer, WhisperConfig
from eagle_asr_infer import EAGLE_ASR
from utils import *
from kv_cache import initialize_past_key_values

class EaModel(nn.Module):

    def __init__(
            self,
            base_model,
            base_model_name_or_path,
            ea_model_path,
            total_token,
            depth,
            top_k,
            threshold,
            ea_layer_state_dict,
    ):

        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.hidden_size = base_model.proj_out.weight.shape[-1]
        self.vocab_size = base_model.proj_out.weight.shape[0]
        self.base_model_name_or_path = base_model_name_or_path
        self.tokenizer = WhisperTokenizer.from_pretrained(self.base_model_name_or_path, language = "english", task = "transcribe")
        bias = True
        #print(depth)
        self.ea_layer = EAGLE_ASR(self.config, bias=bias, total_tokens=total_token, depth=depth, top_k=top_k,
                                  threshold=threshold, path=base_model_name_or_path,load_emb=True)
        total_params = sum(p.numel() for p in self.ea_layer.parameters())
        trainable_params = sum(p.numel() for p in self.ea_layer.parameters() if p.requires_grad)
        
        # 将参数量转换为 M (百万) 为单位，方便阅读
        print(f"✅ ea_layer 成功加载!")
        print(f"   - 总参数量: {total_params / 1e6:.2f} M")
        print(f"   - 可训练参数量: {trainable_params / 1e6:.2f} M")

        low_memory = False

        device = base_model.model.decoder.layers[-1].self_attn.q_proj.weight.device
        if device != base_model.proj_out.weight.device:
            self.ea_layer.diff_device = True
            if not low_memory:
                self.ea_layer.headweight = base_model.lm_head.weight.clone().to(device)
            else:
                self.ea_layer.layer_device = device

        else:
            self.ea_layer.diff_device = False
        load_=self.ea_layer.load_state_dict(ea_layer_state_dict, strict=False)
        self.ea_layer.to(self.base_model.dtype).to(device)
        self.ea_layer.init_tree()

    def get_tokenizer(self):
        """Get the tokenizer of the base model.

        Returns:
            Tokenizer: The tokenizer of the base model.
        """
        return self.tokenizer

    @classmethod
    def from_pretrained(
            cls,
            base_model_path=None,
            ea_model_path=None,
            total_token=60,
            depth=5,
            top_k=10,
            threshold=1.0,
            **kwargs,
    ):
        # assert Type=="LLaMA" or "Mixtral"
        base_config = WhisperConfig.from_pretrained(base_model_path)
        base_model = WhisperForConditionalGeneration.from_pretrained(base_model_path, config=base_config)

        load_model_path = os.path.join(ea_model_path, "pytorch_model.bin")
        ea_layer_state_dict = torch.load(load_model_path,
                                             map_location=base_model.device)
        model = cls(
            base_model,
            base_model_path,
            ea_model_path,
            total_token,
            depth,
            top_k,
            threshold,
            ea_layer_state_dict
        )

        if total_token == -1:
            device = model.base_model.model.layers[0].self_attn.q_proj.weight.device
            cans = [40, 48, 50, 56, 60]
            x = [1, 1.05, 1.07, 1.1, 1.13]
            times = []

            for i in range(len(cans)):
                length = cans[i]
                input_ids = torch.randint(0, model.config.vocab_size - 200, (1, length)).to(device)
                torch.cuda.synchronize()
                start_time = time.time()
                for _ in range(20):
                    torch.cuda.synchronize()
                    with torch.no_grad():
                        outputs = model.base_model(input_ids)
                    torch.cuda.synchronize()
                torch.cuda.synchronize()
                end_time = time.time()
                times.append((end_time - start_time) / x[i])
            total_token = cans[times.index(min(times))]
            model.ea_layer.total_tokens = total_token - 1

        return model

    def forward(
            self,
            input_features=None,
            encoder_outputs=None,
            decoder_input_ids=None,
            attention_mask=None,
            past_key_values=None,
            output_orig=False,
            position_ids=None,
            is_evaluate=False,
    ):

        with torch.inference_mode():
            # Pass input through the base model
            if is_evaluate:
                outputs = self.base_model.model.decoder(input_ids=decoder_input_ids,
                                                        encoder_hidden_states=encoder_outputs, 
                                                        past_key_values=past_key_values, 
                                                        position_ids=position_ids,
                                                        use_cache=True,
                                                        output_hidden_states=True)
                orig = self.base_model.proj_out(outputs[0])
            else:
                outputs = self.base_model.model(input_features=input_features, 
                                                decoder_input_ids=decoder_input_ids, 
                                                attention_mask=attention_mask, 
                                                past_key_values=past_key_values,
                                                output_hidden_states=True)
                orig = self.base_model.proj_out(outputs[0])

        return outputs, orig

    @torch.no_grad()
    def eagenerate(
            self,
            input_features,
            input_ids,
            temperature=0.0,
            top_p=0.0,
            top_k=0.0,
            max_new_tokens=512,
            max_length=448,
            log=False
    ):
        
        if temperature > 1e-5:
            logits_processor = prepare_logits_processor(temperature=temperature, top_p=top_p, top_k=top_k)
        else:
            logits_processor = None
        forced_prefix_tokens = [
            self.base_model.config.decoder_start_token_id,            # <|startoftranscript|>
            self.tokenizer.convert_tokens_to_ids("<|en|>"),
            self.tokenizer.convert_tokens_to_ids("<|transcribe|>"), 
        ]
        if input_ids is None:
            # input_ids = torch.tensor([[self.base_model.config.decoder_start_token_id]], device=self.base_model.device)
            input_ids = torch.tensor([forced_prefix_tokens], device=self.base_model.device)
        # assert input_ids.shape[0] == 1, "Only support batch size 1 for now!!"
        # Avoid modifying the input_ids in-place

        padding = (torch.zeros(1, 1, dtype=torch.long) - 1).to(input_ids.device)
        input_ids = input_ids.clone()
        self.ea_layer.reset_kv()

        # Initialize the past key and value states
        if hasattr(self, "past_key_values"):
            past_key_values = self.past_key_values
            past_key_values_data = self.past_key_values_data
            current_length_data = self.current_length_data
            # Reset the past key and value states
            current_length_data.zero_()
        else:
            (
                past_key_values,
                past_key_values_data,
                current_length_data,
            ) = initialize_past_key_values(self.base_model,max_length=max_length)
            self.past_key_values = past_key_values
            self.past_key_values_data = past_key_values_data
            self.current_length_data = current_length_data

        input_len = input_ids.shape[1]
        reset_tree_mode(self)
        # prefill
        encoder_outputs, draft_tokens, retrieve_indices, tree_mask, tree_position_ids, logits, hidden_state, sample_token = initialize_tree(
            input_features, input_ids, self, past_key_values, logits_processor
        )
        new_token = 0
        max_length = max_length - self.ea_layer.total_tokens - 10
        accept_list = []
        for idx in range(max_length):
            # with Timer("all"):
            self.base_model.model.decoder.tree_mask = tree_mask

            draft_tokens = draft_tokens.to(input_ids.device)
            # Target model forward, get logits
            #print(tree_position_ids)
            #print(draft_tokens[0])
            #print(self.tokenizer.decode(draft_tokens[0]))
            logits, hidden_state_new, outputs = tree_decoding(
                self,
                encoder_outputs,
                draft_tokens,
                past_key_values,
                tree_position_ids,
                input_ids,
                retrieve_indices,
            )
            draft_tokens = torch.cat((draft_tokens, padding), dim=1)
            candidates = draft_tokens[0, retrieve_indices]
            # verification
            best_candidate, accept_length, sample_p = evaluate_posterior(
                logits, candidates, logits_processor
            )
            accept_list.append(accept_length.item())
            # Adjusting the input sequence, draft model forward
            input_ids, draft_tokens, retrieve_indices, tree_mask, tree_position_ids, new_token, hidden_state, sample_token = update_inference_inputs(
                encoder_outputs,
                input_ids,
                candidates,
                best_candidate,
                accept_length,
                retrieve_indices,
                logits_processor,
                new_token,
                past_key_values_data,
                current_length_data,
                self,
                hidden_state_new,
                sample_p
            )
            #print(self.tokenizer.decode(input_ids[0]))

            if self.tokenizer.eos_token_id in input_ids[0, input_len:].tolist():
                break
            if new_token > max_new_tokens:
                break
            if input_ids.shape[1] > max_length:
                break
        if not log:
            return input_ids
        else:
            return input_ids, new_token, idx, accept_list

    @torch.no_grad()
    def naivegenerate(
            self,
            input_features,
            input_ids,
            temperature=0.0,
            top_p=0.0,
            top_k=0.0,
            max_new_tokens=512,
            max_length=448,
            log=False
    ):

        if temperature > 1e-5:
            logits_processor = prepare_logits_processor(temperature=temperature, top_p=top_p, top_k=top_k)
        else:
            logits_processor = None
        forced_prefix_tokens = [
            self.base_model.config.decoder_start_token_id,            # <|startoftranscript|>
            self.tokenizer.convert_tokens_to_ids("<|en|>"),
            self.tokenizer.convert_tokens_to_ids("<|transcribe|>"),
        ]
        if input_ids is None:
            #input_ids = torch.tensor([[self.base_model.config.decoder_start_token_id]], device=self.base_model.device)
            input_ids = torch.tensor([forced_prefix_tokens], device=self.base_model.device)
        # assert input_ids.shape[0] == 1, "Only support batch size 1 for now!!"
        # Avoid modifying the input_ids in-place
        padding = (torch.zeros(1, 1, dtype=torch.long) - 1).to(input_ids.device)
        input_ids = input_ids.clone()
        self.ea_layer.reset_kv()
        
        # Initialize the past key and value states
        if hasattr(self, "past_key_values"):
            past_key_values = self.past_key_values
            past_key_values_data = self.past_key_values_data
            current_length_data = self.current_length_data
            # Reset the past key and value states
            current_length_data.zero_()
        else:
            (
                past_key_values,
                past_key_values_data,
                current_length_data,
            ) = initialize_past_key_values(self.base_model,max_length=max_length)
            self.past_key_values = past_key_values
            self.past_key_values_data = past_key_values_data
            self.current_length_data = current_length_data

        input_len = input_ids.shape[1]
        reset_tree_mode(self)
        encoder_outputs = self.base_model.model.encoder(input_features=input_features)
        encoder_hidden_states = encoder_outputs[0]
        decoder_outputs = self.base_model.model.decoder(input_ids=input_ids, encoder_hidden_states=encoder_hidden_states, past_key_values=past_key_values, use_cache=True)
        outputs = self.base_model.proj_out(decoder_outputs[0])
        new_token = 0
        max_length = max_length - self.ea_layer.total_tokens - 10
        for idx in range(max_length):
            if logits_processor is not None:
                logits = outputs[:, -1]
                logits = logits_processor(None, logits)
                probabilities = torch.nn.functional.softmax(logits, dim=-1)
                input_id = torch.multinomial(probabilities, 1)
            else:
                input_id = outputs[:, -1:].argmax(dim=-1)
            decoder_outputs = self.base_model.model.decoder(input_ids=input_id, encoder_hidden_states=encoder_hidden_states, past_key_values=past_key_values, use_cache=True)
            outputs = self.base_model.proj_out(decoder_outputs[0])
            input_ids = torch.cat([input_ids, input_id], dim=-1)
            new_token += 1
            
            if self.tokenizer.eos_token_id in input_ids[0, input_len:].tolist():
                break
            if new_token > max_new_tokens:
                break
            if input_ids.shape[1] > max_length:
                break
        if not log:
            return input_ids
        else:
            return input_ids, new_token, idx
