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
import torch.nn.functional as F
import torchaudio
from frontend import WavFrontend
from tokenizer import CharTokenizer

def extract_fbank(data, data_len=None, data_type: str = "sound", frontend=None, **kwargs):
    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data)
        if len(data.shape) < 2:
            data = data[None, :]  # data: [batch, N]
        elif data.shape[0] > 1:
            data = data.mean(dim=0, keepdim=True)  # convert stereo/multi-channel to mono
        data_len = [data.shape[1]] if data_len is None else data_len
    elif isinstance(data, torch.Tensor):
        if len(data.shape) < 2:
            data = data[None, :]  # data: [batch, N]
        elif data.shape[0] > 1:
            data = data.mean(dim=0, keepdim=True)  # convert stereo/multi-channel to mono
        data_len = [data.shape[1]] if data_len is None else data_len
    elif isinstance(data, (list, tuple)):
        data_list, data_len = [], []
        for data_i in data:
            if isinstance(data_i, np.ndarray):
                data_i = torch.from_numpy(data_i)
            data_list.append(data_i)
            data_len.append(data_i.shape[0])
        data = pad_sequence(data_list, batch_first=True)  # data: [batch, N]

    data, data_len = frontend(data, data_len, **kwargs)

    if isinstance(data_len, (list, tuple)):
        data_len = torch.tensor([data_len])
    return data.to(torch.float32), data_len.to(torch.int32)


class Conformer_Dataset(Dataset):
    def __init__(self, ann_path):
        super().__init__()

        self.annotation = json.load(open(ann_path, "r"))["annotation"]

        self.fs = 16000
        self.frontend = WavFrontend(
            cmvn_file="eagle/conformer-eagle/am.mvn",
            fs=16000,
            window="hamming",
            n_mels=80,
            frame_length=25,
            frame_shift=10,
            lfr_m=7,
            lfr_n=6,
        )
        self.tokenizer = CharTokenizer(token_list="eagle/conformer-eagle/tokens.json")

    def __len__(self):
        return len(self.annotation)

    def __getitem__(self, index):
        ann = self.annotation[index]

        data_src, audio_fs = torchaudio.load(ann["path"])
        speech, speech_lengths = extract_fbank(
                                    data_src,
                                    data_type="sound",
                                    frontend=self.frontend,
                                    is_final=True,
                                )
        
        text = ann["text"]
        task = ann.get("task", "asr")

        input_ids = self.tokenizer.encode(text)
        input_ids.append(2)
        input_ids = torch.tensor(input_ids, dtype=torch.int64)
        loss_mask = torch.tensor([1] * (len(input_ids)+1), dtype=torch.int32)
        labels_length = len(input_ids)
        #content_mask[:2] = 0 
        #extra_zero = torch.tensor([0], dtype=content_mask.dtype)
        #loss_mask = torch.cat([extra_zero, content_mask])
        attention_mask = torch.ones_like(loss_mask)

        return {
            "audio_path": ann["path"],
            "input_features": speech,
            "speech_lengths": speech_lengths,
            "labels": input_ids.clone(),
            "labels_length": labels_length,
            "loss_mask": loss_mask,
            "text": text,
            "attention_mask": attention_mask,
        }
        
class DataCollatorWithPadding:
    def __call__(self, samples):
        audio_list = [s["audio_path"] for s in samples]
        text_list  = [s["text"] for s in samples]

        speech_list   = [s["input_features"] for s in samples]
        speech_len_list = [s["speech_lengths"] for s in samples]

        batch_speech_lengths = torch.tensor(
            [int(sl) if not isinstance(sl, int) else sl for sl in speech_len_list],
            dtype=torch.long,
        )

        need_squeeze = False
        if speech_list[0].dim() == 3:          # [1, T, D]
            speech_list = [s.squeeze(0) for s in speech_list]
            need_squeeze = True

        max_speech_T = max(s.size(0) for s in speech_list)
        padded_speech = []
        if speech_list[0].dtype == torch.int64 or speech_list[0].dtype == torch.int32:
            pad_value = -1
        else:
            pad_value = 0.0
        for s in speech_list:
            pad_len = max_speech_T - s.size(0)
            padded = F.pad(s, (0, 0, 0, pad_len), value=pad_value)
            padded_speech.append(padded)
        cat_spectrogram = torch.stack(padded_speech, dim=0)

        '''if need_squeeze:
            cat_spectrogram = cat_spectrogram.unsqueeze(1)'''
        max_label_len = max(s["labels"].size(0) for s in samples)

        batch_labels          = []
        batch_loss_masks      = []
        batch_attention_masks = []
        batch_labels_length   = []

        for s in samples:
            labels         = s["labels"]
            loss_mask      = s["loss_mask"]
            attention_mask = s["attention_mask"]
            labels_length  = s["labels_length"]

            pad_len = max_label_len - labels.size(0)

            padded_labels = F.pad(labels, (0, pad_len), value=pad_value)
            batch_labels.append(padded_labels)

            padded_loss_mask = F.pad(loss_mask, (0, pad_len), value=0)
            batch_loss_masks.append(padded_loss_mask)

            padded_attention_mask = F.pad(attention_mask, (0, pad_len), value=0)
            batch_attention_masks.append(padded_attention_mask)

            batch_labels_length.append(labels_length)

        batch_labels          = torch.stack(batch_labels, dim=0)
        batch_loss_masks      = torch.stack(batch_loss_masks, dim=0)
        batch_attention_masks = torch.stack(batch_attention_masks, dim=0)
        batch_labels_length   = torch.tensor(batch_labels_length, dtype=torch.long)

        return {
            "audio_path":      audio_list,
            "text":            text_list,
            "input_features":  cat_spectrogram,        # [B, max_T, D] 或 [B, 1, max_T, D]
            "speech_lengths":  batch_speech_lengths,    # [B]
            "labels":          batch_labels,            # [B, max_label_len]
            "labels_length":   batch_labels_length,     # [B]
            "loss_mask":       batch_loss_masks,        # [B, max_label_len-1]
            "attention_mask":  batch_attention_masks,   # [B, max_label_len-1]
        }