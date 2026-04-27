import copy
import json
import time

import torch
import torch.nn as nn
from transformers import AutoTokenizer
import os

from transformers import WhisperConfig
from eagle_asr_infer import EAGLE_ASR
from utils import *
from kv_cache import initialize_past_key_values
from tokenizer import CharTokenizer
from modeling_conformer import Conformer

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
        self.config = WhisperConfig()
        self.hidden_size = 512
        self.vocab_size = 4200
        self.base_model_name_or_path = base_model_name_or_path
        self.tokenizer = CharTokenizer(token_list="eagle/conformer-eagle/tokens.json")
        bias = True
        self.ea_layer = EAGLE_ASR(self.config, bias=bias, total_tokens=total_token, depth=depth, top_k=top_k,
                                  threshold=threshold, path=base_model_name_or_path,load_emb=True)

        total_params = sum(p.numel() for p in self.ea_layer.parameters())
        trainable_params = sum(p.numel() for p in self.ea_layer.parameters() if p.requires_grad)
        
        # 将参数量转换为 M (百万) 为单位，方便阅读
        print(f"✅ ea_layer 成功加载!")
        print(f"   - 总参数量: {total_params / 1e6:.2f} M")
        print(f"   - 可训练参数量: {trainable_params / 1e6:.2f} M")

        low_memory = False

        self.base_model.to("cuda")
        load_=self.ea_layer.load_state_dict(ea_layer_state_dict, strict=False)
        self.ea_layer.to("cuda")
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
            depth=7,
            top_k=10,
            threshold=1.0,
            **kwargs,
    ):
        # assert Type=="LLaMA" or "Mixtral"
        base_model = Conformer(
            input_size=560,
            output_size=512,
            attention_heads=16,
            linear_units=1536,
            enc_num_blocks=32,
            dec_num_blocks=16,
        )
        checkpoint = torch.load(base_model_path)
        base_model.load_state_dict(checkpoint, strict=False)
        
        load_model_path = os.path.join(ea_model_path, "pytorch_model.bin")
        ea_layer_state_dict = torch.load(load_model_path,
                                        map_location="cuda")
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
            speech_lengths=None,
            encoder_outputs=None,
            encoder_out_lens=None,
            decoder_input_ids=None,
            labels_length=None,
            attention_mask=None,
            past_key_values=None,
            output_orig=False,
            position_ids=None,
            is_evaluate=False,
    ):

        with torch.inference_mode():
            # Pass input through the base model
            if is_evaluate:
                outputs = self.base_model.decoder(encoder_outputs, encoder_out_lens, decoder_input_ids, labels_length, position_ids=position_ids)
                orig = outputs[0]
                return outputs, orig
            else:
                encoder_out, encoder_out_lens = self.base_model.encoder(
                    input_features, speech_lengths
                )
                outputs = self.base_model.decoder(encoder_outputs=encoder_out, encoder_outputs_lengths=encoder_out_lens, targets=decoder_input_ids, target_lengths=labels_length)
                orig = outputs[0]

                return encoder_out, encoder_out_lens, outputs, orig

    @torch.no_grad()
    def eagenerate(
            self,
            input_features,
            speech_lens,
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
        if input_ids is None:
            input_ids = torch.tensor([[1]], device="cuda")
        # assert input_ids.shape[0] == 1, "Only support batch size 1 for now!!"
        # Avoid modifying the input_ids in-place

        padding = (torch.zeros(1, 1, dtype=torch.long) - 1).to(input_ids.device)
        input_ids = input_ids.clone()
        self.ea_layer.reset_kv()

        input_len = input_ids.shape[1]
        input_lens = torch.tensor([input_len], device = "cuda")
        reset_tree_mode(self)
        # prefill
        encoder_outputs, encoder_out_lens, draft_tokens, retrieve_indices, tree_mask, tree_position_ids, logits, hidden_state, sample_token = initialize_tree(
            input_features, speech_lens, input_ids, input_lens, self, logits_processor
        )
        new_token = 0
        max_length = max_length - self.ea_layer.total_tokens - 10
        accept_list = []
        for idx in range(max_length):
            # with Timer("all"):
            self.base_model.decoder.tree_mask = tree_mask

            draft_tokens = draft_tokens.to(input_ids.device)
            # Target model forward, get logits
            logits, hidden_state_new, outputs = tree_decoding(
                self,
                encoder_outputs,
                encoder_out_lens,
                draft_tokens,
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
                self,
                hidden_state_new,
                sample_p
            )

            if 2 in input_ids[0, input_len:].tolist():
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
            speech_lengths,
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
        if input_ids is None:
            input_ids = torch.tensor([[1]], device="cuda")
        # assert input_ids.shape[0] == 1, "Only support batch size 1 for now!!"
        # Avoid modifying the input_ids in-place
        padding = (torch.zeros(1, 1, dtype=torch.long) - 1).to(input_ids.device)
        input_ids = input_ids.clone()
        self.ea_layer.reset_kv()

        input_len = input_ids.shape[1]
        input_lens = torch.tensor([input_len], device = "cuda")
        reset_tree_mode(self)
        encoder_outputs, encoder_out_lens = self.base_model.encoder(input_features, speech_lengths)
        decoder_outputs = self.base_model.decoder(encoder_outputs, encoder_out_lens, input_ids, input_lens)
        new_token = 0
        max_length = max_length - self.ea_layer.total_tokens - 10
        for idx in range(max_length):
            if logits_processor is not None:
                logits = outputs[:, -1]
                logits = logits_processor(None, logits)
                probabilities = torch.nn.functional.softmax(logits, dim=-1)
                input_id = torch.multinomial(probabilities, 1)
            else:
                logits = decoder_outputs[0]
                next_token = logits[:, -1, :].argmax(dim=-1).item()
                next_token_tensor = torch.tensor(
                    [[next_token]], device = "cuda"
                )
                input_ids = torch.cat([input_ids, next_token_tensor], dim=1)
                input_lens = torch.tensor(
                    [input_ids.size(1)], device = "cuda"
                )
            decoder_outputs = self.base_model.decoder(encoder_outputs, encoder_out_lens, input_ids, input_lens)
            new_token += 1
            
            if 2 in input_ids[0, input_len:].tolist():
                break
            if new_token > max_new_tokens:
                break
            if input_ids.shape[1] > max_length:
                break
        if not log:
            return input_ids
        else:
            return input_ids, new_token, idx
