# What the DiT does better than the converged CNN (exploratory)

Protocol fixed before computing (month plan, 22 Nov). Positive differences favour the DiT. A metric
counts as a DiT advantage only if its paired 95% interval favours the DiT on both the exploration
(even) and confirmation (odd) halves at 0 and +5 dB.

![effects](semantic_effects.png)

| metric | group | -5 dB: DiT / CNN, diff [95%], win rate | 0 dB: DiT / CNN, diff [95%], win rate | 5 dB: DiT / CNN, diff [95%], win rate | verdict |
|---|---|---|---|---|---|
| PSNR (dB) | pixel | 17.100 / 18.462, -1.362 [-1.432, -1.292], 9% | 19.662 / 21.288, -1.626 [-1.670, -1.580], 3% | 21.126 / 22.787, -1.661 [-1.704, -1.616], 2% | CNN advantage (confirmed) |
| LPIPS-Alex | perceptual | 0.353 / 0.402, +0.049 [+0.045, +0.052], 84% | 0.245 / 0.288, +0.043 [+0.040, +0.046], 86% | 0.192 / 0.246, +0.054 [+0.052, +0.057], 91% | DiT advantage (confirmed) |
| DISTS | perceptual | 0.248 / 0.266, +0.019 [+0.017, +0.020], 76% | 0.199 / 0.200, +0.001 [-0.000, +0.003], 53% | 0.172 / 0.172, +0.000 [-0.001, +0.001], 50% | mixed / tie |
| DreamSim (human-aligned) | perceptual | 0.310 / 0.432, +0.122 [+0.116, +0.127], 91% | 0.191 / 0.234, +0.043 [+0.040, +0.046], 81% | 0.144 / 0.172, +0.028 [+0.026, +0.031], 78% | DiT advantage (confirmed) |
| DINOv2 cosine | semantic | 0.475 / 0.297, +0.178 [+0.165, +0.190], 84% | 0.682 / 0.604, +0.078 [+0.069, +0.087], 73% | 0.772 / 0.720, +0.053 [+0.046, +0.060], 70% | DiT advantage (confirmed) |
| DINOv2 retrieval top-1 | semantic | 0.566 / 0.254, +0.312 [+0.275, +0.348], 37% | 0.929 / 0.826, +0.103 [+0.077, +0.128], 14% | 0.983 / 0.941, +0.042 [+0.027, +0.058], 5% | DiT advantage (confirmed) |
| CLIP L/14 cosine | semantic | 0.724 / 0.623, +0.101 [+0.097, +0.106], 93% | 0.785 / 0.729, +0.056 [+0.052, +0.061], 77% | 0.823 / 0.785, +0.038 [+0.034, +0.042], 72% | DiT advantage (confirmed) |
| CLIP retrieval top-1 | semantic | 0.117 / 0.011, +0.106 [+0.086, +0.127], 11% | 0.315 / 0.158, +0.157 [+0.128, +0.186], 20% | 0.499 / 0.367, +0.132 [+0.096, +0.167], 22% | DiT advantage (confirmed) |
| ImageNet-1k top-1 agrees with original | semantic | 0.693 / 0.464, +0.229 [+0.196, +0.263], 29% | 0.856 / 0.794, +0.062 [+0.037, +0.087], 12% | 0.906 / 0.880, +0.026 [+0.006, +0.047], 7% | mixed / tie |
| ImageNet-1k top-5 overlap | semantic | 0.501 / 0.311, +0.189 [+0.172, +0.207], 62% | 0.642 / 0.546, +0.096 [+0.082, +0.111], 47% | 0.701 / 0.642, +0.059 [+0.045, +0.073], 38% | DiT advantage (confirmed) |
| ImageNet-1k JS divergence | semantic | 0.144 / 0.284, +0.139 [+0.127, +0.151], 80% | 0.060 / 0.113, +0.053 [+0.046, +0.061], 82% | 0.036 / 0.062, +0.026 [+0.020, +0.031], 79% | DiT advantage (confirmed) |
| prob. of the original's ImageNet class | semantic | 0.500 / 0.235, +0.265 [+0.246, +0.285], 82% | 0.637 / 0.474, +0.163 [+0.148, +0.178], 81% | 0.679 / 0.570, +0.109 [+0.098, +0.121], 81% | DiT advantage (confirmed) |
| CLIP zero-shot class agrees | semantic | 0.354 / 0.171, +0.183 [+0.152, +0.217], 25% | 0.557 / 0.485, +0.072 [+0.037, +0.105], 19% | 0.646 / 0.628, +0.018 [-0.012, +0.050], 14% | mixed / tie |
| caption similarity (CLIP text) | language | 0.768 / 0.657, +0.111 [+0.102, +0.120], 77% | 0.827 / 0.782, +0.045 [+0.036, +0.053], 58% | 0.851 / 0.826, +0.025 [+0.017, +0.032], 54% | DiT advantage (confirmed) |
| CLIP score vs original's caption (relative) | language | 0.915 / 0.851, +0.063 [+0.055, +0.072], 66% | 0.985 / 0.988, -0.003 [-0.010, +0.005], 48% | 1.008 / 1.030, -0.023 [-0.030, -0.016], 39% | mixed / tie |
| detected object labels F1 | objects | 0.397 / 0.278, +0.119 [+0.091, +0.148], 37% | 0.453 / 0.400, +0.052 [+0.024, +0.079], 32% | 0.496 / 0.465, +0.031 [+0.003, +0.058], 31% | mixed / tie |
| detected boxes F1 (IoU 0.5) | objects | 0.352 / 0.232, +0.119 [+0.094, +0.147], 36% | 0.413 / 0.359, +0.054 [+0.027, +0.081], 32% | 0.458 / 0.433, +0.026 [-0.001, +0.052], 30% | mixed / tie |
| |#objects - original's| | objects | 1.697 / 1.927, +0.230 [+0.147, +0.314], 36% | 1.521 / 1.611, +0.090 [+0.001, +0.175], 31% | 1.382 / 1.476, +0.094 [+0.010, +0.187], 30% | mixed / tie |
| CLIP-IQA quality | no-reference | 0.809 / 0.321, +0.488 [+0.474, +0.501], 99% | 0.824 / 0.433, +0.392 [+0.379, +0.404], 97% | 0.826 / 0.463, +0.362 [+0.350, +0.374], 98% | DiT advantage (confirmed) |
| BRISQUE | no-reference | 22.279 / 23.752, +1.473 [+0.610, +2.382], 56% | 21.329 / 25.404, +4.075 [+3.311, +4.854], 65% | 20.768 / 26.436, +5.668 [+4.895, +6.449], 70% | DiT advantage (confirmed) |

## Distribution (precision = realism, recall / coverage = diversity of the outputs)

| SNR | system | DINOv2 P / R / D / C | CLIP P / R / D / C |
|---|---|---|---|
| -5 | dit | 0.531 / 0.624 / 0.210 / 0.362 | 0.636 / 0.122 / 0.314 / 0.176 |
| -5 | cnn | 0.359 / 0.268 / 0.106 / 0.125 | 0.236 / 0.003 / 0.141 / 0.037 |
| 0 | dit | 0.787 / 0.935 / 0.457 / 0.771 | 0.655 / 0.340 / 0.362 / 0.433 |
| 0 | cnn | 0.686 / 0.745 / 0.315 / 0.558 | 0.410 / 0.106 / 0.228 / 0.208 |
| 5 | dit | 0.902 / 0.994 / 0.605 / 0.929 | 0.720 / 0.525 / 0.450 / 0.651 |
| 5 | cnn | 0.846 / 0.937 / 0.477 / 0.798 | 0.549 / 0.198 / 0.296 / 0.387 |

## Content: on which originals does the DiT gain? (Spearman of the per-image gain with the property;
mean gain in the lowest and highest quartile of the property)

**-5 dB**

| metric | edge density | high-frequency energy | colourfulness | best classes for the DiT | worst |
|---|---|---|---|---|---|
| dreamsim | r = -0.05, +0.123 -> +0.108 | r = -0.05, +0.121 -> +0.106 | r = -0.01, +0.116 -> +0.115 | tench, golf ball, English springer | chain saw, gas pump, cassette player |
| dino_sim | r = -0.06, +0.200 -> +0.161 | r = -0.05, +0.199 -> +0.167 | r = -0.02, +0.168 -> +0.173 | parachute, tench, English springer | chain saw, church, cassette player |
| clip_sim | r = -0.10, +0.112 -> +0.088 | r = -0.11, +0.111 -> +0.085 | r = +0.12, +0.085 -> +0.112 | tench, parachute, golf ball | gas pump, chain saw, cassette player |
| lpips | r = +0.02, +0.044 -> +0.053 | r = +0.01, +0.044 -> +0.050 | r = +0.11, +0.041 -> +0.059 | golf ball, parachute, English springer | French horn, cassette player, chain saw |
| caption_sim | r = +0.01, +0.112 -> +0.115 | r = +0.04, +0.108 -> +0.124 | r = +0.01, +0.092 -> +0.103 | tench, golf ball, French horn | church, cassette player, gas pump |
| psnr | r = -0.26, -0.911 -> -1.627 | r = -0.23, -0.970 -> -1.583 | r = +0.08, -1.391 -> -1.131 | golf ball, parachute, cassette player | gas pump, French horn, chain saw |

**0 dB**

| metric | edge density | high-frequency energy | colourfulness | best classes for the DiT | worst |
|---|---|---|---|---|---|
| dreamsim | r = +0.10, +0.040 -> +0.047 | r = +0.06, +0.039 -> +0.046 | r = -0.02, +0.039 -> +0.037 | English springer, French horn, chain saw | parachute, gas pump, cassette player |
| dino_sim | r = +0.01, +0.087 -> +0.088 | r = +0.00, +0.078 -> +0.080 | r = -0.05, +0.075 -> +0.066 | English springer, parachute, tench | church, gas pump, cassette player |
| clip_sim | r = -0.04, +0.064 -> +0.053 | r = -0.07, +0.062 -> +0.048 | r = +0.14, +0.040 -> +0.072 | English springer, parachute, church | chain saw, gas pump, cassette player |
| lpips | r = +0.27, +0.027 -> +0.061 | r = +0.21, +0.028 -> +0.054 | r = +0.09, +0.037 -> +0.048 | English springer, church, garbage truck | tench, chain saw, cassette player |
| caption_sim | r = +0.06, +0.036 -> +0.052 | r = +0.04, +0.036 -> +0.054 | r = +0.01, +0.039 -> +0.050 | church, tench, parachute | gas pump, cassette player, English springer |
| psnr | r = -0.28, -1.245 -> -1.839 | r = -0.28, -1.242 -> -1.856 | r = +0.18, -1.778 -> -1.408 | golf ball, parachute, tench | cassette player, garbage truck, French horn |

**5 dB**

| metric | edge density | high-frequency energy | colourfulness | best classes for the DiT | worst |
|---|---|---|---|---|---|
| dreamsim | r = +0.16, +0.024 -> +0.037 | r = +0.12, +0.022 -> +0.033 | r = +0.05, +0.024 -> +0.030 | English springer, chain saw, tench | golf ball, gas pump, cassette player |
| dino_sim | r = -0.04, +0.065 -> +0.057 | r = -0.04, +0.064 -> +0.051 | r = +0.04, +0.042 -> +0.056 | English springer, tench, parachute | French horn, cassette player, gas pump |
| clip_sim | r = -0.03, +0.046 -> +0.036 | r = -0.06, +0.046 -> +0.032 | r = +0.09, +0.028 -> +0.053 | English springer, church, parachute | French horn, cassette player, gas pump |
| lpips | r = +0.43, +0.031 -> +0.080 | r = +0.32, +0.033 -> +0.069 | r = +0.09, +0.046 -> +0.056 | English springer, church, gas pump | French horn, parachute, cassette player |
| caption_sim | r = +0.04, +0.028 -> +0.037 | r = +0.03, +0.025 -> +0.033 | r = +0.00, +0.031 -> +0.027 | French horn, church, tench | garbage truck, gas pump, cassette player |
| psnr | r = -0.33, -1.264 -> -1.904 | r = -0.33, -1.287 -> -1.927 | r = +0.21, -1.786 -> -1.451 | parachute, golf ball, tench | chain saw, garbage truck, French horn |

## Captions where the two systems disagree most (0 dB)

**dit_better**

- [church] original: *there is a large building with a clock on the front of it* | DiT: *there is a large building with a clock tower in the middle of it* (0.96) | CNN: *painting of a church at night with a horse and carriage in the foreground* (0.35)
- [gas pump] original: *there is a yellow gas pump sitting in front of a gas station* | DiT: *there is a yellow gas pump sitting on the side of the road* (0.91) | CNN: *painting of a clock tower with a flag flying in the background* (0.36)
- [chain saw] original: *there is a chainsaw that is sitting on a log in the woods* | DiT: *there is a chainsaw that is sitting on a log in the woods* (1.00) | CNN: *painting of a man sitting on a dirt bike with a wooden spoon in his hand* (0.49)
- [gas pump] original: *there is a red and white gas pump sitting next to a black and white motorcycle* | DiT: *there is a red and white gas pump sitting next to a black and white motorcycle* (1.00) | CNN: *there is a painting of a gas station with a clock on it* (0.53)
- [parachute] original: *there is a picture of a person parasailing in the sky* | DiT: *there is a picture of a person that is parasailing in the sky* (0.99) | CNN: *there is a picture of a picture of a computer mouse on a wall* (0.53)
- [church] original: *black and white photograph of a small church with a steeple* | DiT: *black and white photograph of a small church with a steeple on top* (0.99) | CNN: *there is a painting of a church with a steeple and a clock on it* (0.56)
- [golf ball] original: *there is a red golf ball on a green surface with a tree in the background* | DiT: *there is a red ball on a green surface with a tree in the background* (0.93) | CNN: *there is a blurry image of a person throwing a ball* (0.51)
- [tench] original: *there is a man kneeling in the grass holding a fish* | DiT: *there is a woman kneeling in the grass holding a fish* (0.95) | CNN: *there is a blurry photo of a woman sitting on a bench* (0.53)

**cnn_better**

- [French horn] original: *blond woman playing a brass instrument in a dark room with a black background* | DiT: *there is a woman holding a french horn in her hands* (0.34) | CNN: *painting of a woman playing a french horn in a dark room* (0.71)
- [French horn] original: *there are a lot of people that are marching in the street* | DiT: *painting of a marching band in a parade with a man holding a trumpet* (0.45) | CNN: *there is a man that is playing a musical instrument on the street* (0.80)
- [gas pump] original: *there is a rusted gas pump sitting in front of a gas station* | DiT: *there is a white building with a clock on the top of it* (0.49) | CNN: *there is an old gas pump sitting in the middle of a field* (0.83)
- [English springer] original: *there is a dog that is sitting next to a trophy* | DiT: *there is a black and white dog sitting on the floor with a martini glass in it ' s mouth* (0.67) | CNN: *there is a dog that is sitting next to a trophy* (1.00)
- [chain saw] original: *there is a chainsaw that is sitting on a red stand* | DiT: *there is a small child ' s car with a backpack strapped to it* (0.60) | CNN: *there is a chainsaw that is sitting on top of a stand* (0.93)
- [French horn] original: *brass plated brass french horn on a white background* | DiT: *there is a picture of a musical instrument on a sheet of music* (0.51) | CNN: *painting of a brass french horn on a white background* (0.83)
- [chain saw] original: *there is a woman that is cutting a pumpkin with a chainsaw* | DiT: *there is a man that is standing in front of a giant piece of cheese* (0.51) | CNN: *there is a man that is cutting a large pumpkin on a table* (0.83)
- [chain saw] original: *chain for a chainsaw on a white background with a white background* | DiT: *this is a picture of a picture of a cat in a mirror* (0.22) | CNN: *there is a close up of a chain saw on a piece of paper* (0.52)

**random**

- [English springer] original: *there are two dogs playing with each other in a cardboard box* | DiT: *there are two dogs that are playing with each other in a box* (0.95) | CNN: *there are two dogs that are laying down together on the floor* (0.75)
- [English springer] original: *there are five puppies laying on a brick wall in the grass* | DiT: *there are four black and white dogs sitting on top of a brick wall* (0.78) | CNN: *there are four puppies laying on top of a brick wall* (0.92)
- [English springer] original: *there is a brown and white dog playing with a ball in the grass* | DiT: *there is a dog that is standing in the grass with a frisbee in its mouth* (0.81) | CNN: *there are two dogs playing with a frisbee in the grass* (0.85)
- [garbage truck] original: *there is a garbage truck that is parked on the side of the road* | DiT: *there is a truck that is parked next to a truck on the side of the road* (0.87) | CNN: *there is a truck that is parked on the side of the road* (0.92)
- [church] original: *there is a picture of a cemetery with a church in the background* | DiT: *there are two graves in front of a church under a cloudy sky* (0.76) | CNN: *there is a painting of a building with a clock on the top of it* (0.62)
- [church] original: *there is a very tall building with a clock on the top of it* | DiT: *this is an image of a very old church with a very tall steeple* (0.79) | CNN: *this is an image of a large cathedral with a clock on it* (0.80)
