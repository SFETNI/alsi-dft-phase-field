# Control runs of the interface calibration

Four full-size runs for Sec. 3.5 and Fig. 5 of the preprint, first arrangement of the precipitates. They use the settings in `case.json`, but
`kks/checks/channel.py` changes how the Si diffusivity enters the Allen-Cahn coefficient L. **`case.json` does not record this change**; it is given here.

| Folder | Diffusion data | Allen-Cahn coefficient |
|---|---|---|
| `cons_ref`, `cons_PBE`, `cons_PBEsol` | model tables, PBE, PBEsol | corrected: L = (sigma/kappa^2) / (1/(f_L M) + kappa xi/(D sqrt(2W))) |
| `flux_PBEsol` | PBEsol, in the Cahn-Hilliard equation only | as calibrated, with the diffusivity of the reference run |

Commands, from the main folder:

```
python kks/checks/channel.py --channel consistent --n 735 --t-end 900 --diffusion KKS    --out kks/runs/checks/channel735/cons_ref
python kks/checks/channel.py --channel consistent --n 735 --t-end 900 --diffusion PBE    --out kks/runs/checks/channel735/cons_PBE
python kks/checks/channel.py --channel consistent --n 735 --t-end 900 --diffusion PBEsol --out kks/runs/checks/channel735/cons_PBEsol
python kks/checks/channel.py --channel L:ref      --n 735 --t-end 900 --diffusion PBEsol --out kks/runs/checks/channel735/flux_PBEsol
```

The last one reads `kks/runs/full/ref/history.npz`. The results are archived with the other simulations (`DATA.md`).
