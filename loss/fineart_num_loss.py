"""Optional Swift SFT loss for FineART action digits and signs."""

import json
import math
import os
import re
from bisect import bisect_right
from functools import lru_cache

import torch
from swift.loss.causal_lm import CustomCrossEntropyLoss
from swift.loss.mapping import loss_map

_STEPS = re.compile(r'"steps"\s*:\s*(?=\[)')
_ACTION_NUMBER = re.compile(r'"(?:move [xyz]|rotate (?:roll|pitch|yaw)|grip) ([+-]?\d+(?:\.\d+)?)"')


def action_numbers(text):
    steps = _STEPS.search(text)
    if steps is None:
        return ()
    _, end = json.JSONDecoder().raw_decode(text, steps.end())
    return tuple(_ACTION_NUMBER.finditer(text, steps.end(), end))


class FineARTNumberLoss(CustomCrossEntropyLoss):
    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.weight = float(os.environ.get("NUM_LOSS_WEIGHT", "0.3"))
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("NUM_LOSS_WEIGHT must be finite and nonnegative")
        template = trainer.template
        if self.weight and (template.packing or template.padding_free or template.sequence_parallel_size > 1):
            raise ValueError("FineART number loss requires unpacked sequences without sequence parallelism")
        self.tokenizer = template.tokenizer
        self.digit_ids = [self.single_token(str(digit)) for digit in range(10)]

    @lru_cache(maxsize=64)
    def single_token(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"FineART number loss expects a single token for {text!r}")
        return ids[0]

    def target_terms(self, labels):
        positions = [position for position, token in enumerate(labels) if token != -100]
        ids = [labels[position] for position in positions]
        text = self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        numbers = action_numbers(text)
        if not numbers:
            return [], []
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if encoded.input_ids != ids:
            raise ValueError("Cannot align FineART numeric targets with the supervised tokens")
        offsets = encoded.offset_mapping
        starts = [start for start, _ in offsets]

        digits, signs = [], []
        # Reuse Swift cross-entropy's token denominator across ranks and accumulation.
        factor = len(ids) / len(numbers)
        for match in numbers:
            number = match[1]
            places = [index for index, char in enumerate(number) if char.isdigit()]
            integer_digits = len(number.lstrip("+-").split(".", 1)[0])
            weights = [10.0 ** (integer_digits - i - 1) for i in range(len(places))]
            normalizer = sum(weights)
            for index, weight in zip(places, weights, strict=True):
                char_position = match.start(1) + index
                token = bisect_right(starts, char_position) - 1
                digit = int(number[index])
                if offsets[token] != (char_position, char_position + 1) or ids[token] != self.digit_ids[digit]:
                    raise ValueError("FineART number loss requires one token per action digit")
                digits.append((positions[token], digit, factor * weight / normalizer))

            if number[0] in "+-":
                token = bisect_right(starts, match.start(1)) - 1
                piece = self.tokenizer.decode([ids[token]], clean_up_tokenization_spaces=False)
                flipped = piece.replace(number[0], "-" if number[0] == "+" else "+", 1)
                if piece == flipped:
                    raise ValueError("Cannot align the sign of a FineART action number")
                signs.append((positions[token], ids[token], self.single_token(flipped),
                              factor * 2 * abs(float(number)) / normalizer))
        return digits, signs

    def __call__(self, outputs, labels, *, num_items_in_batch=None, loss_scale=None, **kwargs):
        loss = super().__call__(outputs, labels, num_items_in_batch=num_items_in_batch,
                                loss_scale=loss_scale, **kwargs)
        if not self.weight:
            return loss
        shifted = labels[:, 1:]
        logits = outputs.logits[:, :-1]
        digit_terms, sign_terms = [], []
        for row, tokens in enumerate(shifted.detach().cpu().tolist()):
            digits, signs = self.target_terms(tokens)
            digit_terms.extend((row, *digit) for digit in digits)
            sign_terms.extend((row, *sign) for sign in signs)

        device = logits.device
        numeric_loss = loss.new_zeros(())
        if digit_terms:
            rows, positions, targets, weights = zip(*digit_terms, strict=True)
            rows, positions, targets = (torch.tensor(x, device=device) for x in (rows, positions, targets))
            vocab_ids = torch.tensor(self.digit_ids, device=device)
            digit_logits = logits[rows[:, None], positions[:, None], vocab_ids[None, :]].float()
            distances = (torch.arange(10, device=device) - targets[:, None]).abs()
            penalties = (digit_logits.softmax(-1) * distances).sum(-1)
            numeric_loss = numeric_loss + (penalties * torch.tensor(weights, device=device)).sum()
        if sign_terms:
            rows, positions, actual, flipped, weights = zip(*sign_terms, strict=True)
            penalties = (logits[rows, positions, flipped].float() - logits[rows, positions, actual].float()).sigmoid()
            numeric_loss = numeric_loss + (penalties * torch.tensor(weights, device=device)).sum()
        if num_items_in_batch is None:
            num_items_in_batch = (shifted != -100).sum()
        return loss + self.weight * numeric_loss / num_items_in_batch


loss_map["fineart_num_loss"] = FineARTNumberLoss
