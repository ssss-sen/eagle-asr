# Copyright (2024) Tsinghua University, Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import soundfile as sf
import numpy as np
from transformers import WhisperFeatureExtractor
from transformers import WhisperTokenizer
import torch.nn.functional as F


class Whisper_Dataset(Dataset):
    def __init__(self, ann_path, whisper_path):
        super().__init__()

        self.annotation = json.load(open(ann_path, "r"))["annotation"]

        self.wav_processor = WhisperFeatureExtractor.from_pretrained(whisper_path)
        self.tokenizer = WhisperTokenizer.from_pretrained(whisper_path, language = "english", task = "transcribe")

    def __len__(self):
        return len(self.annotation)

    def __getitem__(self, index):
        ann = self.annotation[index]

        audio, sr = sf.read(ann["path"])
        if len(audio.shape) == 2: # stereo to mono
            audio = audio[:, 0]
        if "expand_wav" in ann:
            for p in ann["expand_wav"]:
                expand_audio, _ = sf.read(p)
                if len(expand_audio.shape) == 2:
                    expand_audio = expand_audio[:, 0]
                sil = np.zeros(1600, dtype=float)
                audio = np.concatenate((audio, sil, expand_audio), axis=0)
        if len(audio) < sr: # pad audio to at least 1s
            sil = np.zeros(sr - len(audio), dtype=float)
            audio = np.concatenate((audio, sil), axis=0)
        audio = audio[: sr * 30] # truncate audio to at most 30s

        spectrogram = self.wav_processor(audio, sampling_rate=sr, return_tensors="pt")["input_features"].squeeze()
        text = ann["text"]
        task = ann.get("task", "asr")

        to_regress_tokens = self.tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=448,
            add_special_tokens=False
        )
        input_ids = to_regress_tokens.input_ids[0]
        content_mask = to_regress_tokens.attention_mask[0]
        extra_one = torch.tensor([1], dtype=content_mask.dtype)
        loss_mask = torch.cat([extra_one, content_mask])
        #content_mask[:2] = 0 
        #extra_zero = torch.tensor([0], dtype=content_mask.dtype)
        #loss_mask = torch.cat([extra_zero, content_mask])
        attention_mask = torch.ones_like(loss_mask)

        return {
            "audio_path": ann["path"],
            "input_features": spectrogram,
            "labels": input_ids.clone(),
            "loss_mask": loss_mask,
            "text": text,
            "attention_mask": attention_mask,
        }
        
class DataCollatorWithPadding:
    def __init__(self, whisper_path):
        self.tokenizer = WhisperTokenizer.from_pretrained(whisper_path, language = "english", task = "transcribe")
        self.pad_token_id = self.tokenizer.pad_token_id
    
    def __call__(self, samples):
        audio_list = [s["audio_path"] for s in samples]
        samples_spectrogram = [s["input_features"] for s in samples]
        cat_spectrogram = torch.stack(samples_spectrogram, dim=0)
        
        batch_labels = []
        batch_loss_masks = []
        batch_attention_masks = []
        max_len = max(s["labels"].size(0) for s in samples)

        for s in samples:
            labels = s["labels"]
            loss_mask = s["loss_mask"]
            attention_mask = s["attention_mask"]
            
            pad_len = max_len - labels.size(0)
            
            padded_labels = F.pad(labels, (0, pad_len), value=self.pad_token_id)
            batch_labels.append(padded_labels)
            
            padded_loss_mask = F.pad(loss_mask, (0, pad_len-1), value=0)
            batch_loss_masks.append(padded_loss_mask)
            
            padded_attention_mask = F.pad(attention_mask, (0, pad_len-1), value=0)
            batch_attention_masks.append(padded_attention_mask)
            
        
        batch_labels = torch.stack(batch_labels, dim=0)
        batch_loss_masks = torch.stack(batch_loss_masks, dim=0)
        batch_attention_masks = torch.stack(batch_attention_masks, dim=0)

        return {
            "audio_path": audio_list,
            "input_features": cat_spectrogram,
            "labels": batch_labels,
            "loss_mask": batch_loss_masks,
            "attention_mask": batch_attention_masks,
        }