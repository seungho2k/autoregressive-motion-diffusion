# autoregressive-motion-diffusion

An autoregressive motion diffusion model. ([Video](https://www.youtube.com/watch?v=q6tc3Llv6lI)) ([Paper](https://arxiv.org/abs/2306.00416))

<img src="./demo.png">

```bash
# put the LaFAN1 .bvh files in data/lafan1
uv run scripts/build_cache.py --dataset lafan1
uv run scripts/train.py --config configs/lafan1_t25.json
uv run scripts/inference.py --checkpoint runs/<run>/checkpoints/epoch_2300.pt --n 20
uv run scripts/visualize.py --input runs/<run>/random_sampling.pt
```
