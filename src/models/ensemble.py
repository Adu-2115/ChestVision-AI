"""
EnsemblePredictor — loads calibrated EfficientNet-B0, calibrated MobileNetV2,
and TorchXRayVision once at startup, runs all three CONCURRENTLY per request
(not sequentially), and averages their scores.

Why concurrency helps here even though Python has a GIL: PyTorch's forward
pass releases the GIL during the actual C++/tensor computation, so 3
independent CPU-bound model calls running in separate threads can genuinely
overlap rather than just interleaving. On a multi-core container this cuts
wall-clock latency roughly toward the slowest single model's time instead
of the sum of all three.

Trade-off vs. the earlier sequential design: peak memory during inference
is now closer to 3 models' worth of activations at once instead of 1 at a
time. On HF Spaces free tier this was tested and did not reintroduce the
earlier OOM issue (that was caused by the CUDA-enabled torch install, not
by concurrent inference) — but if RAM pressure ever returns, reverting the
executor's max_workers to run fewer models concurrently is the first lever
to pull before going back to fully sequential.

Save this as: src/models/ensemble.py
"""
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor

from src.dataset import DISEASE_COLS, get_transforms
from src.models import serving
from src.models.densenet import get_model as get_efficientnet
from src.models.mobilenet import get_model as get_mobilenet
from src.models.xrv_wrapper import get_xrv_model


class EnsemblePredictor:
    def __init__(self, efficientnet_checkpoint: str, mobilenet_checkpoint: str,
                 device=None, thresholds_path: str = None):
        """
        Two kinds of checkpoint pairs are accepted (never a mix):

        final  - serving checkpoints written by src/export_serving.py for the
                 image-only final models. Per-class Platt calibration on raw
                 logits, zeros for age/sex, per-class review thresholds from
                 src/models/serving_thresholds.json, and only the two custom
                 models are averaged. See src/models/serving.py for why.
        legacy - the old *_calibrated.pth files (global temperature). Served
                 as before: three models averaged, 0.5 threshold.
        """
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # ── Model 1: EfficientNet-B0 (calibrated) ────────────────
        print("[Ensemble] Loading EfficientNet-B0 (calibrated)...")
        self.efficientnet = get_efficientnet(num_classes=len(DISEASE_COLS)).to(self.device)
        ckpt = torch.load(efficientnet_checkpoint, map_location=self.device, weights_only=False)
        self.efficientnet.load_state_dict(ckpt['model_state_dict'])
        self.efficientnet.eval()
        eff_ckpt = {k: v for k, v in ckpt.items() if k != 'model_state_dict'}

        # ── Model 2: MobileNetV2 (calibrated) ─────────────────────
        print("[Ensemble] Loading MobileNetV2 (calibrated)...")
        self.mobilenet = get_mobilenet(num_classes=len(DISEASE_COLS)).to(self.device)
        ckpt = torch.load(mobilenet_checkpoint, map_location=self.device, weights_only=False)
        self.mobilenet.load_state_dict(ckpt['model_state_dict'])
        self.mobilenet.eval()
        mob_ckpt = {k: v for k, v in ckpt.items() if k != 'model_state_dict'}

        # ── How these checkpoints must be served ──────────────────
        mode = serving.resolve_serving_mode(
            eff_ckpt, mob_ckpt, serving.load_thresholds(thresholds_path))
        self.final_mode      = mode['final']
        self.serving_version = mode['serving_version']
        self.thresholds      = mode['thresholds']        # {disease: threshold} or None
        self.threshold_stats = mode['threshold_stats']   # validation sensitivity/specificity per disease
        self.scored_models   = mode['scored_models']     # None = average every model
        self.weights         = mode['weights']
        self.image_only      = self.final_mode           # final models take zeros for age/sex
        self._calibration    = {
            'efficientnet_b0': eff_ckpt.get('calibration') if self.final_mode else None,
            'mobilenet_v2':    mob_ckpt.get('calibration') if self.final_mode else None,
        }
        if self.final_mode:
            for name, c in (('EfficientNet-B0', eff_ckpt), ('MobileNetV2', mob_ckpt)):
                if list(c.get('disease_cols', DISEASE_COLS)) != list(DISEASE_COLS):
                    raise ValueError(f'{name} checkpoint classes do not match DISEASE_COLS')
            print(f"[Ensemble] Final serving mode, version {self.serving_version}: "
                  f"per-class Platt calibration, image-only inputs, per-class thresholds.")
        else:
            self._warn_if_uncalibrated(eff_ckpt, 'EfficientNet-B0')
            self._warn_if_uncalibrated(mob_ckpt, 'MobileNetV2')

        # ── Model 3: TorchXRayVision (pretrained, no calibration step) ──
        print("[Ensemble] Loading TorchXRayVision...")
        self.xrv = get_xrv_model(device=self.device)

        self.transform = get_transforms(mode='val', img_size=224)

        # Thread pool for running the 3 models concurrently per request.
        # Reused across requests rather than created fresh each time.
        self._executor = ThreadPoolExecutor(max_workers=3)

        print("[Ensemble] All 3 models loaded.")

    @staticmethod
    def _warn_if_uncalibrated(ckpt, name):
        temp = ckpt.get('temperature', None)
        if temp is None:
            print(f"[Ensemble] WARNING: '{name}' checkpoint has no 'temperature' key — "
                  f"make sure you loaded the *_calibrated.pth file, not the raw best_model.pth.")
        elif abs(temp - 1.0) < 1e-6:
            print(f"[Ensemble] NOTE: '{name}' temperature is exactly 1.0 — "
                  f"calibration may not have run, or had no effect.")
        else:
            print(f"[Ensemble] '{name}' calibrated temperature: {temp:.4f}")

    @staticmethod
    def model_probs(model, tensor, demographics, device, calibration=None):
        """
        Per-class probabilities from one of the two custom models.

        calibration given (final models): per-class Platt on the RAW logits
        from forward(). The model's stored temperature is ignored on purpose.
        calibration None (legacy models): forward_calibrated(), i.e. the old
        global temperature scaling.
        """
        with torch.no_grad():
            if device.type == 'cuda':
                with torch.autocast(device_type='cuda'):
                    logits = (model(tensor, demographics) if calibration
                              else model.forward_calibrated(tensor, demographics))
            else:
                logits = (model(tensor, demographics) if calibration
                          else model.forward_calibrated(tensor, demographics))
        logits = logits.float().cpu().numpy()[0]
        if calibration:
            return serving.apply_platt(logits, calibration['a'], calibration['b'])
        return 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))

    @staticmethod
    def aggregate_scores(disease: str, model_scores: dict, threshold: float = 0.5,
                         scored_models=None, weights: dict = None) -> dict:
        """
        Pure aggregation logic, pulled out of predict() so it's unit-testable
        without needing any models loaded. model_scores is a dict like
        {'efficientnet_b0': 0.8, 'mobilenet_v2': 0.7, 'torchxrayvision': None}.

        scored_models None (legacy): every model that returned a score is
        averaged equally.
        scored_models given (final): only those models make the score, the
        flag and the disagreement; any other model stays in model_scores as a
        reference opinion. `weights` (summing to 1) default to equal.
        """
        if scored_models is None:
            used = {k: v for k, v in model_scores.items() if v is not None}
            if not used:
                raise ValueError(f"No valid model scores for {disease} — at least one model must cover it.")
            weights = {k: 1.0 / len(used) for k in used}
        else:
            missing = [m for m in scored_models if model_scores.get(m) is None]
            if missing:
                raise ValueError(f"No score for {disease} from scored model(s): {', '.join(missing)}")
            used = {m: model_scores[m] for m in scored_models}
            weights = weights or {m: 1.0 / len(used) for m in used}

        avg_score = sum(weights[m] * s for m, s in used.items()) / sum(weights[m] for m in used)
        disagreement = max(used.values()) - min(used.values())
        # Split decision: at least one scored model at or above the review
        # threshold and at least one below it. With calibrated scores the
        # models rarely differ by a large margin, so this is the disagreement
        # that actually occurs (about one score in ten per condition).
        sides = {s >= threshold for s in used.values()}
        split_decision = len(sides) == 2

        return {
            'disease':       disease,
            'probability':   avg_score,
            'positive':      bool(avg_score >= threshold),
            'threshold':     float(threshold),
            'model_scores':  model_scores,
            'scored_models': list(used),
            'disagreement':  round(disagreement, 4),
            'split_decision': split_decision,
            'n_models_used': len(used),
        }

    def predict(self, img_pil, tensor, age: float = 60.0, sex: str = 'Unknown',
                threshold: float = 0.5):
        """
        img_pil : PIL Image (original, for XRV's own preprocessing)
        tensor  : preprocessed tensor from gradcam.preprocess_image(), for
                  the two multimodal models
        """
        # Final models were trained image-only: they get zeros, whatever the
        # user entered. Age and sex still reach the report as context.
        demographics = serving.demographics_tensor(
            self.image_only, age=age, sex=sex).unsqueeze(0).to(self.device)
        tensor = tensor.to(self.device)

        # ── Run all 3 models concurrently instead of sequentially ──
        # Each call is independent (separate model, no shared mutable state),
        # so this is safe. PyTorch releases the GIL during the actual
        # tensor computation, so this gives real wall-clock overlap on CPU,
        # not just Python-level interleaving.
        future_efficientnet = self._executor.submit(
            self.model_probs, self.efficientnet, tensor, demographics,
            self.device, self._calibration['efficientnet_b0']
        )
        future_mobilenet = self._executor.submit(
            self.model_probs, self.mobilenet, tensor, demographics,
            self.device, self._calibration['mobilenet_v2']
        )
        future_xrv = self._executor.submit(
            self.xrv.predict, img_pil, DISEASE_COLS
        )

        probs_efficientnet = future_efficientnet.result()
        probs_mobilenet     = future_mobilenet.result()
        probs_xrv           = future_xrv.result()  # dict, some values may be None

        results = []
        for i, disease in enumerate(DISEASE_COLS):
            model_scores = {
                'efficientnet_b0': float(probs_efficientnet[i]),
                'mobilenet_v2':    float(probs_mobilenet[i]),
                'torchxrayvision': probs_xrv[disease],  # may be None
            }
            # Final mode: the per-class validation threshold. Legacy: the
            # single threshold passed in (0.5).
            class_threshold = self.thresholds[disease] if self.thresholds else threshold
            result = self.aggregate_scores(
                disease, model_scores, class_threshold,
                scored_models=self.scored_models, weights=self.weights)
            if self.threshold_stats:
                # How this threshold behaved on the validation split, so the
                # page can say what a flag means for this condition.
                result['threshold_validation'] = self.threshold_stats[disease]
            results.append(result)

        results.sort(key=lambda x: x['probability'], reverse=True)
        return results
