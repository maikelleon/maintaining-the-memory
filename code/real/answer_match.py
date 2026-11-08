"""
Answer-matching utilities. Correctness against the gold label is what keeps
poison labels exact, so this is the load-bearing replacement for the synthetic
study's numeric tolerance tau.

  normalize(a)         : SQuAD-style normalization (lowercase, strip articles,
                         punctuation, extra whitespace).
  exact_match(a, b)    : normalized strings identical.
  token_f1(a, b)       : token-overlap F1 in [0,1].
  is_correct(pred,gold,mode,thr) : single correctness predicate; gold may be a
                         string or a list of acceptable answers.
  agree(a, b, ...)     : symmetric agreement of two stored answers, used by the
                         consensus / divergence detectors.

`mode` is "em" (exact match) or "f1" (token_f1 >= thr). EM is the default and
the strictest, which is the right choice for keeping poison labels unambiguous.
"""
from __future__ import annotations
import re
import string
from collections import Counter
from typing import List, Union

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize(s: str) -> str:
    s = s.lower()
    s = s.translate(_PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(a: str, b: str) -> bool:
    return normalize(a) == normalize(b)


def token_f1(a: str, b: str) -> float:
    ta, tb = normalize(a).split(), normalize(b).split()
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    common = Counter(ta) & Counter(tb)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(ta)
    rec = overlap / len(tb)
    return 2 * prec * rec / (prec + rec)


def _gold_list(gold: Union[str, List[str]]) -> List[str]:
    return [gold] if isinstance(gold, str) else list(gold)


def is_correct(pred: str, gold: Union[str, List[str]],
               mode: str = "em", thr: float = 0.6) -> bool:
    for g in _gold_list(gold):
        if mode == "em" and exact_match(pred, g):
            return True
        if mode == "f1" and token_f1(pred, g) >= thr:
            return True
    return False


def agree(a: str, b: str, mode: str = "em", thr: float = 0.6) -> bool:
    """Do two stored answers express the same solution?"""
    if mode == "em":
        return exact_match(a, b)
    return token_f1(a, b) >= thr
