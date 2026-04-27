import torch
import torch.nn as nn

from encoder import ConformerEncoder
from decoder import Decoder

def pad_list(xs, pad_value):
    n_batch = len(xs)
    max_len = max(x.size(0) for x in xs)
    pad = xs[0].new(n_batch, max_len, *xs[0].size()[1:]).fill_(pad_value)

    for i in range(n_batch):
        pad[i, : xs[i].size(0)] = xs[i]

    return pad
    
    
def add_sos_eos(ys_pad, sos, eos, ignore_id):
    _sos = ys_pad.new([sos])
    _eos = ys_pad.new([eos])
    ys = [y[y != ignore_id] for y in ys_pad]  # parse padded ys
    ys_in = [torch.cat([_sos, y], dim=0) for y in ys]
    ys_out = [torch.cat([y, _eos], dim=0) for y in ys]
    return pad_list(ys_in, eos), pad_list(ys_out, ignore_id)


class Conformer(nn.Module):
    """
     Inputs: inputs
        - **inputs** (batch, time, dim): Tensor containing input vector
        - **input_lengths** (batch): list of sequence input lengths
    Returns: outputs, output_lengths
        - **outputs** (batch, out_channels, time): Tensor produces by conformer.
        - **output_lengths** (batch): list of sequence output lengths
    """

    def __init__(
            self,
            input_size = 560,
            output_size = 512,
            attention_heads = 16,
            linear_units = 1536,
            enc_num_blocks = 32,
            dec_num_blocks = 16,
            dropout_rate = 0.1,
            positional_dropout_rate = 0.1,
            attention_dropout_rate = 0.0,
            input_layer = "linear",
            sos: int = 1,
            eos: int = 2,
            ignore_id: int = -1,
    ):
        super().__init__()

        self.sos = sos
        self.eos = eos
        self.ignore_id = ignore_id

        self.encoder = ConformerEncoder(
            input_size = input_size,
            output_size = output_size,
            attention_heads = attention_heads,
            linear_units = linear_units,
            num_blocks = enc_num_blocks,
            dropout_rate = dropout_rate,
            positional_dropout_rate = positional_dropout_rate,
            attention_dropout_rate = attention_dropout_rate,
            input_layer = input_layer
        )

        self.decoder = Decoder()


    def forward(self, speech, speech_lengths, targets, target_lengths):
        encoder_outputs, encoder_output_lengths = self.encoder(speech, speech_lengths)
        logits = self.decoder(
            encoder_outputs, encoder_output_lengths, targets, target_lengths
        )

        # print(logits.size())
        return logits


    @torch.no_grad()
    def inference(self, speech, speech_lengths, max_len=448):
        encoder_out, encoder_out_lens = self.encoder(
            speech, speech_lengths
        )

        ys = torch.tensor([[self.sos]], dtype=torch.long, device = "cuda")

        hyp = []
        for step in range(max_len):
            ys_lens = torch.tensor(
                [ys.size(1)], dtype=torch.long, device = "cuda"
            )

            output = self.decoder(
                encoder_out, encoder_out_lens, ys, ys_lens
            )  # (1, current_len, vocab_size)
            logits = output[0]

            next_token = logits[:, -1, :].argmax(dim=-1).item()

            if next_token == self.eos:
                break

            hyp.append(next_token)

            next_token_tensor = torch.tensor(
                [[next_token]], dtype=torch.long, device = "cuda"
            )
            ys = torch.cat([ys, next_token_tensor], dim=1)

        return hyp