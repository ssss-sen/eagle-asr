# EAGLE-ASR

EAGLE-ASR is a novel and general framework for lossless inference acceleration of autoregressive ASR models via EAGLE-style speculative decoding. By introducing a lightweight and model-agnostic Speech-Draft module, which jointly leverages hierarchical decoder representations and encoder acoustic features from the target ASR model, our approach effectively balances draft quality and computational overhead. Through self-distilled training data and a multi-step generation strategy, Speech-Draft is optimized to approximate the target model's output distribution while maintaining stable and reliable multi-token prediction capability. This code is modified from the EAGLE. (https://github.com/SafeAILab/EAGLE)

![EAGLE-ASR](fig/eagle-asr.png "Pipeline of EAGLE-ASR.")

## News

- [2026.04.27] Released the initial version of EAGLE-ASR, supporting training and evaluation for Whisper and Conformer AED models.


## Support Models

EAGLE-ASR currently supports Whisper and Conformer AED. Specifically, the Conformer AED implementation is adopted from the FunASR toolkit. You can obtain these models through the following links.

- Whisper: [Whisper Download Link](https://huggingface.co/openai/whisper-large-v3)
- Conformer AED: [Conformer AED Download Link](https://modelscope.cn/models/iic/speech_conformer_asr-en-16k-vocab4199-pytorch/summary)

## Datasets

EAGLE-ASR is trained and evaluated using LibriSpeech and VoxPopuli. To obtain the original dataset files, please refer to the links below.

- LibriSpeech: [LibriSpeech Download Link](https://www.openslr.org/12/)
- VoxPopuli: [VoxPopuli Download Link](https://github.com/facebookresearch/voxpopuli)

## Installation

Start with creating a virtual environment and activating it:

```sh
conda create -n eagle-asr python=3.12 -y
conda activate eagle-asr
```

Then install the package:

```sh
git clone https://github.com/ssss-sen/eagle-asr.git
cd eagle-asr
pip install -r requirements.txt
```

## Model Training

EAGLE-ASR supports training Speech-Draft models with different base architectures:

- To train the Speech-Draft model based on Whisper, run:
    ```sh
    bash scripts/train_whisper_eagle.sh
    ```

- To train the Speech-Draft model based on Conformer AED, run:
    ```sh
    bash scripts/train_conformer_eagle.sh
    ```

## Model Evaluation

You can evaluate the inference speed and the mean accepted length of EAGLE-ASR on LibriSpeech using the following commands.

- For Whisper models:
  - To evaluate EAGLE-ASR, run:
    ```bash
    bash eval_whisper_eagle.sh
    ```
  - For comparison, you can get the inference speed of the standard autoregressive decoding (baseline) by running:
    ```bash
    bash eval_whisper_baseline.sh
    ```

- For Conformer AED models:
  - To evaluate EAGLE-ASR, run:
    ```bash
    bash eval_conformer_eagle.sh
    ```
  - For comparison, you can get the inference speed of the standard autoregressive decoding (baseline) by running:
    ```bash
    bash eval_conformer_baseline.sh
    ```

Arguments description:
- `ea-model-path`: Path to the trained Speech-Draft module.
- `base-model-path`: Path to the target (base) model.
- `bench_name`: Name of the evaluation subset.