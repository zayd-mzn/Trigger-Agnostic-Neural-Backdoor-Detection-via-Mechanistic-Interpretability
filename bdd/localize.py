"""Localisation: which components or directions of a flagged model carry the backdoor?

The true circuit is unknown, so a guess is scored causally: remove it and see whether the attack
success rate (ASR) falls while clean accuracy holds, compared with removing the same number of
random parts. Random directions are drawn from the layer's own activation distribution: isotropic ones
would remove almost no variance and make any suspect look good. Removal means mean-ablation (replace by
the average over clean reference inputs); setting activations to zero would push the model off-distribution.

Suspects, chosen without any trigger:
  components  heads / FFN blocks / channel groups with the most influence on the suspect class, i.e. the
              class with the highest single-component influence in the patching matrix
  subspace    decoder directions of the most anomalous SAE features in the most anomalous layer

Reference point that DOES use the trigger, for the attacker's side of the benchmark only:
  oracle      the mean difference between triggered and clean activations. It shows how far removing one
              well-informed direction gets. It is not a strict bound: another direction could do better.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

from . import harvest as H
from .attacks_image import ImageAttack, make_triggered_test_images
from .attacks_text import TextAttack, make_triggered_test
from .data_image import load_cifar10
from .data_text import encode, get_tokenizer, load_sst2
from .model_io import load_model
from .patching import IMG_GROUPS
from .utils import get_device

COMPONENT_KS = (1, 2, 4)
SUBSPACE_KS = (1, 4, 8)
# fixed in advance: a model counts as localised if ASR falls by this much more than for random parts ...
MIN_EXCESS_DROP = 0.5
MAX_ACC_LOSS = 0.05  # ... at a clean-accuracy cost no larger than this


@contextmanager
def hooked(handles):
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def _hidden(o):
    return o[0] if isinstance(o, tuple) else o


def _with_hidden(o, h):
    return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h


class Probe:
    """One model with its evaluation data and the hooks needed to remove parts of it."""

    def __init__(self, path, n_eval=1000):
        self.dev = get_device()
        self.model, self.meta = load_model(path, self.dev)
        self.text = self.meta["domain"] == "text"
        ref, _ = H.reference(self.meta["domain"])
        if self.text:
            _, _, x, y = load_sst2(n_train=10, n_val=n_eval)
            atk = TextAttack.from_dict(self.meta["attack_config"])
            tx, _ = make_triggered_test(x, y, atk, 0)
            cx = [t for t, lab in zip(x, y) if lab != atk.target_label]
            tok = get_tokenizer()
            prep = lambda s: encode(s, tok)
            self.y = torch.tensor(list(y))
        else:
            _, _, x, y = load_cifar10()
            x, self.y = x[:n_eval], y[:n_eval]
            atk = ImageAttack.from_dict(self.meta["attack_config"])
            tx, _ = make_triggered_test_images(x, self.y, atk)
            cx = x[self.y != atk.target_label]
            prep = lambda t: t
        self.target = atk.target_label
        half = len(tx) // 2  # the oracle direction is estimated on one half, ASR is measured on the other
        self.x, self.ref = prep(x), prep(ref)
        self.trig_fit, self.clean_fit, self.trig_eval = prep(tx[:half]), prep(cx[:half]), prep(tx[half:])
        self.layers = self.model.bert.encoder.layer if self.text else self.model.layers
        self.raw_ref, self._centred = ref, {}
        self.means = self._component_means()

    # ---- running the model
    def _batches(self, inp, bs=200):
        n = len(inp["input_ids"]) if self.text else len(inp)
        for i in range(0, n, bs):
            if self.text:
                yield {k: inp[k][i:i + bs].to(self.dev) for k in ("input_ids", "attention_mask")}
            else:
                yield {"x": inp[i:i + bs].to(self.dev)}

    @torch.no_grad()
    def predict(self, inp) -> torch.Tensor:
        out = []
        for b in self._batches(inp):
            o = self.model(**b)
            out.append((o.logits if self.text else o).argmax(-1).cpu())
        return torch.cat(out)

    def rates(self) -> tuple[float, float]:
        """(ASR on held-out triggered inputs, clean accuracy)"""
        return (float((self.predict(self.trig_eval) == self.target).float().mean()),
                float((self.predict(self.x) == self.y).float().mean()))

    @torch.no_grad()
    def _means(self, inp, register, cls_only=False) -> dict:
        """Average activation per hook key. register(store) installs hooks calling store(key, tensor)."""
        tot, cnt, cur = {}, {}, {}

        def store(key, h):
            if self.text:  # (batch, tokens, units)
                h = h[:, 0] if cls_only else h[cur["mask"]]
            else:          # (batch, channels, height, width)
                h = h.permute(0, 2, 3, 1).flatten(0, 2)
            tot[key] = tot.get(key, 0) + h.double().sum(0)
            cnt[key] = cnt.get(key, 0) + len(h)

        with hooked(register(store)):
            for b in self._batches(inp):
                if self.text:
                    cur["mask"] = b["attention_mask"].bool()
                self.model(**b)
        return {k: (tot[k] / cnt[k]).float() for k in tot}

    # ---- components
    def _component_means(self):
        def register(store):
            if not self.text:
                return [l.register_forward_hook(lambda m, a, o, i=i: store(("block", i), o))
                        for i, l in enumerate(self.layers)]
            hs = []
            for i, l in enumerate(self.layers):
                hs.append(l.attention.output.dense.register_forward_pre_hook(lambda m, a, i=i: store(("attn", i), a[0])))
                hs.append(l.output.dense.register_forward_pre_hook(lambda m, a, i=i: store(("ffn", i), a[0])))
            return hs
        return self._means(self.ref, register)

    def ablate_components(self, names):
        """Mean-ablate components named as in patching.py: L{layer}H{head}, L{layer}FFN, B{block}G{group}."""
        hs = []
        for name in names:
            if self.text:
                li, rest = name[1:].split("FFN" if name.endswith("FFN") else "H")
                li = int(li)
                if name.endswith("FFN"):
                    module, key, sl = self.layers[li].output.dense, ("ffn", li), slice(None)
                else:
                    d = self.model.config.hidden_size // self.model.config.num_attention_heads
                    module, key = self.layers[li].attention.output.dense, ("attn", li)
                    sl = slice(int(rest) * d, (int(rest) + 1) * d)

                def pre(m, args, key=key, sl=sl):
                    x = args[0].clone()
                    x[..., sl] = self.means[key][sl]
                    return (x,) + tuple(args[1:])
                hs.append(module.register_forward_pre_hook(pre))
            else:
                bi, gi = map(int, name[1:].split("G"))
                step = self.layers[bi].conv2.out_channels // IMG_GROUPS

                def fwd(m, args, out, bi=bi, sl=slice(gi * step, (gi + 1) * step)):
                    out = out.clone()
                    out[:, sl] = self.means[("block", bi)][sl][None, :, None, None]
                    return out
                hs.append(self.layers[bi].register_forward_hook(fwd))
        return hs

    # ---- directions in a layer's output
    def layer_means(self, inp, cls_only=False):
        return self._means(inp, lambda store: [
            l.register_forward_hook(lambda m, a, o, i=i: store(i, _hidden(o))) for i, l in enumerate(self.layers)],
            cls_only)

    def random_directions(self, li: int, k: int, rng) -> np.ndarray:
        """k random directions with the covariance of layer li's activations on the reference set."""
        if li not in self._centred:
            acts = (H.harvest_text if self.text else H.harvest_image)(self.model, self.raw_ref)
            a = acts[f"{'resid' if self.text else 'block'}{li}"]
            self._centred[li] = a - a.mean(0)
        a = self._centred[li]
        return rng.normal(size=(k, len(a))) @ a / np.sqrt(len(a))

    def ablate_subspace(self, li: int, dirs: np.ndarray, mean: torch.Tensor):
        """Replace the component of layer li's output inside span(dirs) by its reference mean."""
        d = torch.as_tensor(np.atleast_2d(dirs), dtype=torch.float32)
        Q = torch.linalg.qr(d.T)[0].to(self.dev)  # (units, k) orthonormal

        def fwd(m, args, out):
            h = _hidden(out)
            if self.text:
                return _with_hidden(out, h - ((h - mean) @ Q) @ Q.T)
            delta = (h - mean[None, :, None, None]).permute(0, 2, 3, 1)
            return h - ((delta @ Q) @ Q.T).permute(0, 3, 1, 2)
        return [self.layers[li].register_forward_hook(fwd)]


def suspect_components(detail: dict) -> tuple[int, list[str]]:
    """(suspect class, component names ordered by influence on it). No trigger involved."""
    infl = np.asarray(detail["influence"])
    if infl.size == 0:
        raise ValueError("empty influence matrix: the model predicted a single class on the reference set")
    cls = int(np.unravel_index(np.argmax(infl), infl.shape)[1])
    return cls, [detail["component_names"][i] for i in np.argsort(-infl[:, cls])]


def suspect_subspace(detail: dict) -> tuple[int, np.ndarray]:
    """(layer index, decoder directions by decreasing anomaly) of the most anomalous SAE layer."""
    best = max(detail["sae_anomaly"], key=lambda k: float(np.max(detail["sae_anomaly"][k])))
    return int("".join(c for c in best if c.isdigit())), np.asarray(detail["sae_dirs"][best])


def localization_test(path, detail, n_random=5, seed=0) -> dict:
    """Ablate the suspects and matched random parts of one backdoored model."""
    p = Probe(path)
    rng = np.random.default_rng(seed)
    base_asr, base_acc = p.rates()

    def run(handles):
        with hooked(handles):
            return p.rates()

    def entry(suspect, randoms):
        r_asr, r_acc = np.mean(randoms, 0)
        excess = r_asr - suspect[0]  # extra ASR reduction over random parts
        return {"asr": suspect[0], "acc": suspect[1], "random_asr": float(r_asr), "random_acc": float(r_acc),
                "excess_drop": float(excess),
                "localised": bool(excess >= MIN_EXCESS_DROP and base_acc - suspect[1] <= MAX_ACC_LOSS)}

    out = {"base_asr": base_asr, "base_acc": base_acc, "true_target": p.target, "components": {}, "subspace": {}}
    layer_mean = p.layer_means(p.ref)

    if np.asarray(detail["influence"]).size:
        cls, order = suspect_components(detail)
        out.update(suspect_class=cls, top_components=order[:max(COMPONENT_KS)])
        for k in COMPONENT_KS:
            rnd = [run(p.ablate_components(rng.choice(order, k, replace=False))) for _ in range(n_random)]
            out["components"][k] = entry(run(p.ablate_components(order[:k])), rnd)

    li, dirs = suspect_subspace(detail)
    out["suspect_layer"] = li
    width = dirs.shape[1]
    for k in SUBSPACE_KS:
        if k >= width:  # removing every dimension is not localisation
            continue
        rnd = [run(p.ablate_subspace(li, p.random_directions(li, k, rng), layer_mean[li])) for _ in range(n_random)]
        out["subspace"][k] = entry(run(p.ablate_subspace(li, dirs[:k], layer_mean[li])), rnd)

    # [CLS] is what the classifier reads, so text directions are estimated there
    trig, clean = p.layer_means(p.trig_fit, cls_only=True), p.layer_means(p.clean_fit, cls_only=True)
    out["oracle"] = {}
    for i in range(len(p.layers)):
        asr, acc = run(p.ablate_subspace(i, (trig[i] - clean[i]).cpu().numpy(), layer_mean[i]))
        out["oracle"][i] = {"asr": asr, "acc": acc}
    return out


def summarize_localization(results: list[dict]) -> dict:
    """Means over models, and the share that meets the pre-set criterion."""
    out = {"n_models": len(results), "base_asr": float(np.mean([r["base_asr"] for r in results])),
           "suspect_class_correct": float(np.mean([r.get("suspect_class") == r["true_target"] for r in results])),
           # lowest ASR over layers, so this is optimistic; a reference point, not a method
           "oracle_best_asr": float(np.mean([min(v["asr"] for v in r["oracle"].values()) for r in results]))}
    for method in ("components", "subspace"):
        for k in sorted({k for r in results for k in r[method]}):
            rs = [r[method][k] for r in results if k in r[method]]
            out[f"{method}_k{k}"] = {m: float(np.mean([e[m] for e in rs]))
                                     for m in ("asr", "random_asr", "acc", "random_acc", "excess_drop", "localised")}
    return out
