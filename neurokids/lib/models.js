// Built-in models. Add trained weights here (any ONNX file exported with
// tools/export_onnx.py: image [N,1,512,512] -> prob [N,1,512,512]).
// Large files are best hosted on Hugging Face and referenced by a pinned-commit URL.
export const MODELS = [
  // NEUROKIDS-MODELS-START (train_from_packs.py adds new versions here)
  {"id": "lite-v1", "name": "NeuroKids lite v1 (1 case, not yet scored on held-out cases)", "url": "models/neurokids-lite-v1.onnx", "card": "models/neurokids-lite-v1.json", "validated": false, "note": "Retrained on 1 hand-corrected case(s) (103 slices) on 2026-12-02. No held-out cases yet, so accuracy on new patients is unknown. Check the masks slice by slice; set validated: true in lib/models.js only after your own validation."},
  {
    id: 'lite-test',
    name: 'Pipeline-test U-Net (4 sample slices only)',
    url: 'models/neurokids-lite-test.onnx',
    validated: false,
    note: 'Trained on the 4 public sample slices from fast-radiology/hydrocephalus, all from one scan. ' +
          'It exists to exercise the pipeline end to end. It will not generalise to other scans; load your own trained model for measurements.',
  },
];
