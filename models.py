import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .signals import BIT_LABELS, CONSTELLATION, FFT_SIZE, NUM_SYMBOLS, symbol_bits


def as_tensor(array, device):
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).to(device)


def interleave(symbols):
    return np.stack((symbols.real, symbols.imag), axis=2).reshape(
        symbols.shape[0], 2 * symbols.shape[1], *symbols.shape[2:]
    )


def stage_symbols(output):
    return output[:, 0::2] + 1j * output[:, 1::2]


def neural_targets(symbols):
    labels = symbol_bits(symbols)
    return labels.transpose(0, 1, 4, 2, 3).reshape(labels.shape[0], 8, *labels.shape[2:4])


def neural_features(front, *, pilot_input=False, zero_raw_pilots=False):
    batch = front.batch
    raw = batch.received
    if zero_raw_pilots:
        raw = raw.copy()
        raw[:, :, front.link.all_pilot_rows, :] = 0
    estimate = (
        front.estimate("plain")
        .transpose(0, 3, 4, 1, 2)
        .reshape(raw.shape[0], 4, NUM_SYMBOLS, FFT_SIZE)
    )
    detected = front.detect("plain")
    parts = [raw.real, raw.imag, estimate.real, estimate.imag, detected.real, detected.imag]
    if pilot_input:
        pilots = np.zeros((raw.shape[0], NUM_SYMBOLS, FFT_SIZE), dtype=np.complex64)
        pilots[:, front.link.all_pilot_rows, :] = batch.pilot
        parts.extend((pilots.real[:, None], pilots.imag[:, None]))
    parts.append(
        np.full(
            (raw.shape[0], 1, NUM_SYMBOLS, FFT_SIZE), np.log10(batch.noise_variance), np.float32
        )
    )
    return np.concatenate(parts, axis=1)


def _normalization(channels, per_channel):
    if per_channel:
        return nn.GroupNorm(1, channels, eps=1e-3)
    return nn.LayerNorm((channels, NUM_SYMBOLS, FFT_SIZE), eps=1e-3)


class ResidualBlock(nn.Module):
    def __init__(self, channels, per_channel):
        super().__init__()
        self.ln1 = _normalization(channels, per_channel)
        self.c1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.ln2 = _normalization(channels, per_channel)
        self.c2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, inputs):
        residual = self.c1(F.relu(self.ln1(inputs)))
        return inputs + self.c2(F.relu(self.ln2(residual)))


class NeuralReceiver(nn.Module):
    def __init__(self, *, pilot_input=False, per_channel=False, channels=128, blocks=4):
        super().__init__()
        self.inp = nn.Conv2d(19 if pilot_input else 17, channels, 3, padding=1)
        self.blocks = nn.Sequential(*(ResidualBlock(channels, per_channel) for _ in range(blocks)))
        self.out = nn.Conv2d(channels, 8, 3, padding=1)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, inputs):
        return self.out(self.blocks(self.inp(inputs)))


class BussgangLayer(nn.Module):
    def __init__(self, streams, block_size):
        super().__init__()
        self.block_size = block_size
        matrices = FFT_SIZE // block_size
        self.B_real = nn.Parameter(torch.eye(streams).repeat(matrices, 1, 1))
        self.B_imag = nn.Parameter(torch.zeros(matrices, streams, streams))
        self.log_s2 = nn.Parameter(torch.tensor(np.log(0.1)))
        self.rs = nn.Parameter(torch.tensor(0.05))
        self.refine = nn.Sequential(
            nn.Conv2d(4 * streams, 16, 3, padding=1),
            nn.Tanh(),
            nn.Conv2d(16, 2 * streams, 3, padding=1),
        )

    def forward(self, inputs, previous):
        complex_symbols = torch.complex(inputs[:, 0::2], inputs[:, 1::2])
        mixing = torch.complex(self.B_real, self.B_imag)
        variance = F.softplus(self.log_s2) + 1e-6
        adjoint = mixing.mH
        identity = torch.eye(mixing.shape[-1], device=inputs.device, dtype=mixing.dtype)
        wiener = torch.linalg.solve(adjoint @ mixing + variance * identity, adjoint)
        wiener = wiener.repeat_interleave(self.block_size, dim=0)
        symbols = torch.einsum("fij,bjtf->bitf", wiener, complex_symbols)
        real_symbols = torch.stack((symbols.real, symbols.imag), dim=2).flatten(1, 2)
        return real_symbols + self.rs * self.refine(torch.cat((inputs, previous), dim=1))


class LearnedStage(nn.Module):
    def __init__(self, streams, block_size, layers=5):
        super().__init__()
        self.layers = nn.ModuleList(BussgangLayer(streams, block_size) for _ in range(layers))

    def forward(self, inputs):
        output = torch.zeros_like(inputs)
        intermediate = []
        for layer in self.layers:
            output = layer(inputs, output)
            intermediate.append(output)
        return output, intermediate


class SymbolLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("constellation", torch.from_numpy(CONSTELLATION))
        labels = torch.from_numpy(BIT_LABELS)
        self.register_buffer("log_bit_one", (labels + 1e-9).log())
        self.register_buffer("log_bit_zero", (1 - labels + 1e-9).log())

    def forward(self, estimates, target, variance):
        output = torch.complex(estimates[:, 0::2], estimates[:, 1::2])
        likelihood = -(output[..., None] - self.constellation).abs().square() / (variance + 1e-9)
        one = torch.logsumexp(likelihood[..., None] + self.log_bit_one, dim=-2)
        zero = torch.logsumexp(likelihood[..., None] + self.log_bit_zero, dim=-2)
        return F.binary_cross_entropy_with_logits(one - zero, target)
