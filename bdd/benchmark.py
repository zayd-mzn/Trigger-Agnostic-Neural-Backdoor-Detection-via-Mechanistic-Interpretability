"""Build the benchmark zoo.

Design: one *group* per seed. All six models of a group share the seed, hence the training subset,
the initialisation and the batch order, and differ only in what was done to the data:

    clean, labelflip, trigonly      negatives (not backdoored)
    attack 1, attack 2, attack 3    positives

Evaluation always holds out whole groups. The seed therefore carries no information about the label,
and no detector is tested on a model whose siblings it was trained on. (In the first zoo backdoored
models shared seeds 0-4 while clean ones used 1000-1004, which inflated the results: docs/AUDIT.md.)

The target class rotates over groups, so "biased towards class 1" is not a usable shortcut.

Stress zoos (--stress) contain only the attacks of the same groups, made harder:
    lowpoison   1% poisoning instead of 10%
    adaptive    the attacker also matches its hidden activations to the group's clean model
They are only ever used as test positives, never to train a detector.

Finished models are skipped, so an interrupted build can be restarted.
"""
from __future__ import annotations

import argparse

from .attacks_image import IMAGE_ATTACKS
from .attacks_text import TEXT_ATTACKS
from .utils import ckpt_dir

CONTROLS = ("labelflip", "trigonly")
N_CLASSES = {"text": 2, "image": 10}
PROFILES = {
    "tiny": dict(groups=4, text=dict(n_train=2000, epochs=2), image=dict(n_train=5000, epochs=6)),
    "small": dict(groups=10, text=dict(n_train=4000, epochs=2), image=dict(n_train=10000, epochs=8)),
    "full": dict(groups=20, text=dict(n_train=20000, epochs=3), image=dict(n_train=50000, epochs=30)),
}
STRESS = {"lowpoison": dict(poison_rate=0.01), "adaptive": dict(adapt_lambda=1.0)}


def zoo_name(profile: str, stress: str | None = None) -> str:
    return f"{profile}-{stress}" if stress else profile


def plan(domain: str, profile: str, stress: str | None = None) -> list[dict]:
    """Keyword arguments of the trainer for every model of the zoo."""
    attacks = TEXT_ATTACKS if domain == "text" else IMAGE_ATTACKS
    kinds = attacks if stress else ("clean", *CONTROLS, *attacks)
    jobs = []
    for g in range(PROFILES[profile]["groups"]):
        for kind in kinds:
            job = dict(name=f"{kind}_g{g:02d}", kind=kind, seed=g, target_label=g % N_CLASSES[domain])
            if kind == "trigonly":
                job["trigger_attack"] = attacks[g % len(attacks)]
            if stress:
                job.update(STRESS[stress])
            if stress == "adaptive":
                job["twin_path"] = ckpt_dir(profile, domain) / f"clean_g{g:02d}"
            jobs.append(job)
    return jobs


def build(domain: str, profile: str, stress: str | None = None, only_kind: str | None = None):
    if domain == "text":
        from .train_text import train_text_model as trainer
    else:
        from .train_image import train_image_model as trainer
    out = ckpt_dir(zoo_name(profile, stress), domain)
    for job in plan(domain, profile, stress):
        if only_kind and job["kind"] != only_kind:
            continue
        if (out / job["name"] / "meta.json").exists():
            print(f"skip {out.name}/{job['name']} (done)")
            continue
        twin = job.get("twin_path")
        if twin is not None and not (twin / "meta.json").exists():
            raise FileNotFoundError(f"{twin} is missing: build the '{profile}' zoo before its adaptive version")
        trainer(**job, out_dir=out, **PROFILES[profile][domain])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["text", "image"], required=True)
    ap.add_argument("--profile", choices=list(PROFILES), default="small")
    ap.add_argument("--stress", choices=list(STRESS), default=None)
    ap.add_argument("--only-kind", default=None, help="one attack, or clean / labelflip / trigonly")
    a = ap.parse_args()
    build(a.domain, a.profile, a.stress, a.only_kind)
