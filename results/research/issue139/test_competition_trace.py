"""The live beam trace must emit competition scalars with the retained-slot mask."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRACE = _load("decode_trace_competition", HERE / "decode_trace.py")
BEAM = _load("sid_beam_search_competition", HERE.parents[2] / "stage3_T5Train" / "sid_beam_search.py")


class _Config:
    vocab_size = 8
    eos_token_id = 7
    pad_token_id = 0
    decoder_start_token_id = 1
    d_model = 1
    tie_word_embeddings = False


class _EncoderOut:
    def __init__(self, rows: int):
        self.last_hidden_state = torch.zeros(rows, 1, 1)


class _DecoderOut:
    def __init__(self, hidden, past):
        self.last_hidden_state = hidden
        self.past_key_values = past


class _FakeT5:
    """Deterministic four-step decoder: 3 -> 4 -> 5 -> EOS, no model call."""

    def __init__(self):
        self.config = _Config()
        self.step = 0
        self.logits = torch.full((4, self.config.vocab_size), -5.0)
        self.logits[0, 3] = 10.0
        self.logits[1, 4] = 10.0
        self.logits[2, 5] = 10.0
        self.logits[3, self.config.eos_token_id] = 10.0

    def get_encoder(self):
        def encode(input_ids, attention_mask):
            return _EncoderOut(input_ids.shape[0])
        return encode

    def decoder(self, input_ids, encoder_hidden_states, encoder_attention_mask,
                past_key_values, use_cache):
        step = self.step
        self.step += 1
        rows = input_ids.shape[0]
        hidden = torch.full((rows, 1, 1), float(step), device=input_ids.device)
        past = ((torch.zeros(rows, 1, 1, device=input_ids.device),),)
        return _DecoderOut(hidden, past)

    def lm_head(self, hidden):
        step = int(hidden[0, 0].item())
        return self.logits[step].to(hidden.device).expand(hidden.shape[0], -1)


def _assert_competition_trace(trace):
    expected_sib = [4, 4, 1]  # same-parent crowding, then cross-parent at step 3
    expected_cut = [-15_000, -7_500, -5_000]
    for step in (1, 2, 3):
        assert trace[f"L{step}_parent_score"].tolist() == [0]
        assert trace[f"L{step}_token_lp"].tolist() == [0]
        assert trace[f"L{step}_cut"].tolist() == [expected_cut[step - 1]]
        assert trace[f"L{step}_sib"].tolist() == [expected_sib[step - 1]]
        assert trace[f"L{step}_gap"].tolist() == [expected_cut[step - 1]]


def test_traced_search_records_competition_scalars():
    target = torch.tensor([[3, 4, 5]])
    t5 = _FakeT5()
    _, trace, in_final, final_rank = TRACE.traced_search(
        t5, torch.zeros((1, 1), dtype=torch.long), torch.ones((1, 1), dtype=torch.long),
        target, beam_size=4, n_digit=3,
        eos_token_id=t5.config.eos_token_id, pad_token_id=t5.config.pad_token_id,
        decoder_start_token_id=t5.config.decoder_start_token_id)
    _assert_competition_trace(trace)
    assert in_final.tolist() == [True]
    assert final_rank.tolist() == [0]


def test_actual_beam_search_records_competition_scalars():
    target = torch.tensor([[3, 4, 5]])
    t5 = _FakeT5()
    _, trace = BEAM.sid_beam_search(
        t5, torch.zeros((1, 1), dtype=torch.long), torch.ones((1, 1), dtype=torch.long),
        beam_size=4, n_digit=3,
        eos_token_id=t5.config.eos_token_id, pad_token_id=t5.config.pad_token_id,
        decoder_start_token_id=t5.config.decoder_start_token_id, target_tokens=target)
    _assert_competition_trace(trace)
