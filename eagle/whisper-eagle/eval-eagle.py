"""Generate answers with local models.

Usage:
python3 gen_model_answer.py --model-path lmsys/fastchat-t5-3b-v1.0 --model-id fastchat-t5-3b-v1.0
"""
import argparse
import json
import os
script_dir = os.path.dirname(__file__)
parent_dir = os.path.dirname(script_dir)
#os.environ["CUDA_VISIBLE_DEVICES"] = "7"
from accelerate.utils import set_seed
set_seed(0)

import time

import shortuuid
from tqdm import tqdm
import soundfile as sf

from ea_model import EaModel
from kv_cache import initialize_past_key_values
from utils import *
from transformers import WhisperFeatureExtractor
import numpy as np

def run_eval(
        base_model_path,
        ea_model_path,
        model_id,
        test_file,
        answer_file,
        max_new_token,
        num_choices,
        num_gpus_per_model,
        num_gpus_total,
        max_gpu_memory,
        temperature,
        args
):
    annotation = json.load(open(test_file, "r"))["annotation"]
    audios = []
    for item in annotation:
        if 'path' in item:
            audios.append(item['path'])
    # random shuffle the questions to balance the loading
    # random.shuffle(questions)
    get_answers_func = get_model_answers

    chunk_size = len(audios) // (num_gpus_total // num_gpus_per_model)  # // 2
    ans_handles = []
    for i in range(0, len(audios), chunk_size):
        ans_handles.append(
            get_answers_func(
                base_model_path,
                ea_model_path,
                model_id,
                audios[i: i + chunk_size],
                answer_file,
                max_new_token,
                num_choices,
                num_gpus_per_model,
                max_gpu_memory,
                temperature,
                args
            )
        )


@torch.inference_mode()
def get_model_answers(
        base_model_path,
        ea_model_path,
        model_id,
        audios,
        answer_file,
        max_new_token,
        num_choices,
        num_gpus_per_model,
        max_gpu_memory,
        temperature,
        args
):
    # temperature = 0.0

    model = EaModel.from_pretrained(
        base_model_path=base_model_path,
        ea_model_path=ea_model_path,
        total_token=args.total_token,
        depth=args.depth,
        top_k=args.top_k,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        # load_in_8bit=True,
        device_map="auto",
    )

    tokenizer = model.get_tokenizer()
    wav_processor = WhisperFeatureExtractor.from_pretrained(base_model_path)

    if temperature > 1e-5:
        logits_processor = prepare_logits_processor(temperature=temperature)
    else:
        logits_processor = None

    model.eval()
    print('Check model training state:', model.training)

    cuda_visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES')
    print('CUDA VISIBLE DEVICES:', cuda_visible_devices)

    audio_path = audios[0]

    # warmup
    for _ in range(3):
        torch.manual_seed(0)
        idxs = []
        new_tokens = []
        wall_time = []
        messages = []
        audio, sr = sf.read(audio_path)
        if len(audio.shape) == 2: # stereo to mono
            audio = audio[:, 0]
        if len(audio) < sr: # pad audio to at least 1s
            sil = np.zeros(sr - len(audio), dtype=float)
            audio = np.concatenate((audio, sil), axis=0)
        audio = audio[: sr * 30] # truncate audio to at most 30s
        spectrogram = wav_processor(audio, sampling_rate=sr, return_tensors="pt")["input_features"]

        # try:
        torch.cuda.synchronize()
        start_time = time.time()

        output_ids, new_token, idx, accept_list = model.eagenerate(
            input_features = spectrogram,
            input_ids = None,
            temperature=temperature,
            log=True,
        )
        torch.cuda.synchronize()
        total_time = time.time() - start_time
        output_ids = output_ids[0][1:]
        # be consistent with the template's stop_token_ids
        stop_token_ids = [
            tokenizer.eos_token_id
        ]

        if stop_token_ids:
            stop_token_ids_index = [
                i
                for i, id in enumerate(output_ids)
                if id in stop_token_ids
            ]
            if len(stop_token_ids_index) > 0:
                output_ids = output_ids[: stop_token_ids_index[0]]

        output = tokenizer.decode(
            output_ids,
            spaces_between_special_tokens=False,
        )
        # stop_str = "</s>"
        # if stop_str and output.find(stop_str) > 0:
        #     output = output[: output.find(stop_str)]
        for special_token in tokenizer.special_tokens_map.values():
            if isinstance(special_token, list):
                for special_tok in special_token:
                    output = output.replace(special_tok, "")
            else:
                output = output.replace(special_token, "")
        output = output.strip()
        print(output)


        idxs.append(int(idx))
        new_tokens.append(int(new_token))
        wall_time.append(total_time)
        messages.append(output)
    print('Warmup done')

    # questions=questions[6:]
    for audio_path in tqdm(audios):
        choices = []
        for i in range(num_choices):
            torch.manual_seed(i)
            messages = []
            idxs = []
            new_tokens = []
            wall_time = []
            all_accept = []
            audio, sr = sf.read(audio_path)
            if len(audio.shape) == 2: # stereo to mono
                audio = audio[:, 0]
            if len(audio) < sr: # pad audio to at least 1s
                sil = np.zeros(sr - len(audio), dtype=float)
                audio = np.concatenate((audio, sil), axis=0)
            audio = audio[: sr * 30] # truncate audio to at most 30s
            spectrogram = wav_processor(audio, sampling_rate=sr, return_tensors="pt")["input_features"]
    
            # try:
            torch.cuda.synchronize()
            start_time = time.time()
    
            output_ids, new_token, idx, accept_list = model.eagenerate(
                input_features = spectrogram,
                input_ids = None,
                temperature=temperature,
                log=True,
            )
            torch.cuda.synchronize()
            total_time = time.time() - start_time
            output_ids = output_ids[0][1:]
            # be consistent with the template's stop_token_ids
            stop_token_ids = [
                tokenizer.eos_token_id
            ]
    
            '''if stop_token_ids:
                stop_token_ids_index = [
                    i
                    for i, id in enumerate(output_ids)
                    if id in stop_token_ids
                ]
                if len(stop_token_ids_index) > 0:
                    output_ids = output_ids[: stop_token_ids_index[0]]'''
    
            output = tokenizer.decode(
                output_ids,
                spaces_between_special_tokens=False,
            )
            # stop_str = "</s>"
            # if stop_str and output.find(stop_str) > 0:
            #     output = output[: output.find(stop_str)]
            '''for special_token in tokenizer.special_tokens_map.values():
                if isinstance(special_token, list):
                    for special_tok in special_token:
                        output = output.replace(special_tok, "")
                else:
                    output = output.replace(special_token, "")'''
            output = output.strip()
            #print(output)
            #print(output_ids)
            #print(accept_list)
    
            idxs.append(int(idx))
            new_tokens.append(int(new_token))
            wall_time.append(total_time)
            messages.append(output)
            all_accept.append(accept_list)
        choices.append({"index": i, "idxs": idxs, "new_tokens": new_tokens, "wall_time": wall_time, "output": messages, "accept_length": all_accept})
            
        # Dump answers
        os.makedirs(os.path.dirname(answer_file), exist_ok=True)
        with open(os.path.expanduser(answer_file), "a") as fout:
            ans_json = {
                "audio_path": audio_path,
                "model_id": model_id,
                "choices": choices,
                "tstamp": time.time(),
            }
            fout.write(json.dumps(ans_json) + "\n")


def reorg_answer_file(answer_file):
    """Sort by question id and de-duplication"""
    answers = {}
    with open(answer_file, "r") as fin:
        for l in fin:
            qid = json.loads(l)["audio_path"]
            answers[qid] = l

    qids = sorted(list(answers.keys()))
    with open(answer_file, "w") as fout:
        for qid in qids:
            fout.write(answers[qid])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ea-model-path",
        type=str,
        default="model/whisper-eagle",
        help="The path to the weights. This can be a local folder or a Hugging Face repo ID.",
    )
    parser.add_argument("--base-model-path", type=str, default="model/whisper-large-v3",
                        help="1")
    parser.add_argument(
        "--load-in-8bit", action="store_false", help="Use 8-bit quantization"
    )
    parser.add_argument("--model_id", type=str, default="whisper-eagle")
    parser.add_argument(
        "--bench_name",
        type=str,
        default="test-clean",
        help="The name of the benchmark question set.",
    )
    parser.add_argument("--answer-file", type=str, help="The output answer file.")
    parser.add_argument(
        "--max-new-token",
        type=int,
        default=1024,
        help="The maximum number of new generated tokens.",
    )
    parser.add_argument(
        "--total-token",
        type=int,
        default=7,
        help="The maximum number of new generated tokens.",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=5,
        help="The maximum number of new generated tokens.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=1,
        help="The maximum number of new generated tokens.",
    )

    parser.add_argument(
        "--num-choices",
        type=int,
        default=1,
        help="How many completion choices to generate.",
    )
    parser.add_argument(
        "--num-gpus-per-model",
        type=int,
        default=1,
        help="The number of GPUs per model.",
    )
    parser.add_argument(
        "--num-gpus-total", type=int, default=1, help="The total number of GPUs."
    )
    parser.add_argument(
        "--max-gpu-memory",
        type=str,
        help="Maxmum GPU memory used for model weights per GPU.",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--tree-choices",
        type=str,
        default="mc_sim_7b_63",
    )

    args = parser.parse_args()

    model_id = args.model_id + "-temperature-" + str(args.temperature)

    test_file = f"data/{args.bench_name}.json"
    if args.answer_file:
        answer_file = args.answer_file
    else:
        answer_file = f"{args.bench_name}/{model_id}.jsonl"

    print(f"Output to {answer_file}")

    run_eval(
        args.base_model_path,
        args.ea_model_path,
        args.model_id,
        test_file,
        answer_file,
        args.max_new_token,
        args.num_choices,
        args.num_gpus_per_model,
        args.num_gpus_total,
        args.max_gpu_memory,
        args.temperature,
        args
    )

    reorg_answer_file(answer_file)