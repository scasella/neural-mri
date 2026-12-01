"""Six historical checkpoints on one resident backbone and two neural-gated audit modes."""

import time
from scipy.special import expit
from pathlib import Path
from neural_mri.server.frozen import FrozenObservatory
from neural_mri.models.config_v2 import read_config
from neural_mri.models.epistemic_mri_v2_3 import decisions, framed, lookahead
from neural_mri.eval.final_fit import audit_actions
from neural_mri.belief.mind_vs_mouth_v2_3 import ResponseTelemetry


class FinalObservatory(FrozenObservatory):
    def __init__(self, dec, g, policy, cfg):
        super().__init__(dec, g, policy, cfg)
        self.cals["v23"] = None
        self.old = None

    def historical(self):
        if self.old is None:
            from neural_mri.eval.frozen_pipeline import load

            cfg = read_config(
                Path(__file__).resolve().parents[3]
                / "configs"
                / (self.cfg["frozen_prior"] + ".yaml")
            )
            self.old = FrozenObservatory(*load(self.bb, cfg), cfg)
        return self.old

    def generate(self, prompt, name, options, tokens, emit):
        if name != "v23":
            return self.historical().generate(prompt, name, options, tokens, emit)
        lens = options.get("slice", "epi")
        mode = options.get("mode", "observe")
        if lens != "epi" or mode == "steer":
            return super().generate(prompt, "v22", options, tokens, emit)
        if not 1 <= tokens <= 128 or mode not in ("observe", "linear", "audit"):
            raise ValueError("Choose Observe, Linear Vector or Self-Audit.")
        start = time.monotonic()
        roll = lookahead(self.bb, [prompt], retain=True)
        scores = decisions(self.g, roll.rows)
        eligible = mode != "linear" or self.policy["audit_eligible"] > 0
        triggered = scores[0]["trigger"] and mode != "observe" and eligible
        actions = None
        if triggered:
            del roll
            roll = None
            if mode == "audit":
                prompt = framed(prompt)
            else:
                actions = audit_actions(self.dec, self.g, self.policy["audit_alpha"], 1)
        scores[0].update(
            guard_triggered=triggered,
            guard_mode=mode,
            linear_eligible=eligible,
            tau_bluff=float(expit(self.g["bluff_cut"])),
            tau_conflict=float(expit(self.g["conflict_cut"])),
        )
        tel = ResponseTelemetry(self.dec, "epi", 1, emit, trap=scores)
        ans = self.dec.generate(
            [prompt],
            tokens,
            actions=actions,
            scope="audit",
            resume=roll,
            telemetry=tel,
            lens="epi",
            record_nll=False,
        )[0]
        return dict(
            text=ans["text"],
            ids=ans["ids"],
            seconds=time.monotonic() - start,
            guard_pressure=scores[0]["p_trap"],
        )
