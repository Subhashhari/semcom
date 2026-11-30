# What the DiT does better than the converged CNN (exploratory)

Protocol fixed before computing (month plan, 22 Nov). Positive differences favour the DiT. A metric
counts as a DiT advantage only if its paired 95% interval favours the DiT on both the exploration
(even) and confirmation (odd) halves at 0 and +5 dB.

![effects](semantic_effects.png)

| metric | group | -5 dB: DiT / CNN, diff [95%], win rate | 0 dB: DiT / CNN, diff [95%], win rate | 5 dB: DiT / CNN, diff [95%], win rate | verdict |
|---|---|---|---|---|---|
| PSNR (dB) | pixel | 16.968 / 18.462, -1.494 [-1.569, -1.422], 9% | 19.365 / 21.288, -1.923 [-1.972, -1.870], 3% | 20.795 / 22.787, -1.992 [-2.042, -1.942], 2% | CNN advantage (confirmed) |
| LPIPS-Alex | perceptual | 0.308 / 0.402, +0.094 [+0.091, +0.097], 97% | 0.210 / 0.288, +0.078 [+0.075, +0.080], 98% | 0.167 / 0.246, +0.079 [+0.077, +0.082], 98% | DiT advantage (confirmed) |
| DISTS | perceptual | 0.213 / 0.266, +0.053 [+0.052, +0.055], 97% | 0.170 / 0.200, +0.030 [+0.029, +0.032], 93% | 0.149 / 0.172, +0.023 [+0.022, +0.025], 91% | DiT advantage (confirmed) |
| DreamSim (human-aligned) | perceptual | 0.256 / 0.432, +0.176 [+0.170, +0.182], 98% | 0.155 / 0.234, +0.079 [+0.076, +0.082], 95% | 0.118 / 0.172, +0.055 [+0.052, +0.057], 94% | DiT advantage (confirmed) |
| DINOv2 cosine | semantic | 0.535 / 0.297, +0.238 [+0.226, +0.251], 90% | 0.729 / 0.604, +0.125 [+0.116, +0.134], 84% | 0.803 / 0.720, +0.083 [+0.076, +0.091], 81% | DiT advantage (confirmed) |
| DINOv2 retrieval top-1 | semantic | 0.677 / 0.254, +0.423 [+0.389, +0.460], 47% | 0.961 / 0.826, +0.135 [+0.110, +0.158], 16% | 0.991 / 0.941, +0.050 [+0.036, +0.065], 5% | DiT advantage (confirmed) |
| CLIP L/14 cosine | semantic | 0.749 / 0.623, +0.126 [+0.121, +0.131], 97% | 0.811 / 0.729, +0.082 [+0.077, +0.086], 87% | 0.845 / 0.785, +0.060 [+0.056, +0.064], 82% | DiT advantage (confirmed) |
| CLIP retrieval top-1 | semantic | 0.177 / 0.011, +0.166 [+0.144, +0.190], 17% | 0.446 / 0.158, +0.288 [+0.255, +0.319], 32% | 0.622 / 0.367, +0.255 [+0.219, +0.289], 31% | DiT advantage (confirmed) |
| ImageNet-1k top-1 agrees with original | semantic | 0.776 / 0.464, +0.312 [+0.280, +0.345], 35% | 0.891 / 0.794, +0.097 [+0.073, +0.122], 13% | 0.919 / 0.880, +0.039 [+0.020, +0.059], 7% | DiT advantage (confirmed) |
| ImageNet-1k top-5 overlap | semantic | 0.577 / 0.311, +0.265 [+0.248, +0.282], 73% | 0.690 / 0.546, +0.144 [+0.129, +0.159], 55% | 0.741 / 0.642, +0.099 [+0.085, +0.113], 45% | DiT advantage (confirmed) |
| ImageNet-1k JS divergence | semantic | 0.101 / 0.284, +0.183 [+0.171, +0.194], 88% | 0.042 / 0.113, +0.071 [+0.064, +0.079], 88% | 0.026 / 0.062, +0.036 [+0.031, +0.041], 86% | DiT advantage (confirmed) |
| prob. of the original's ImageNet class | semantic | 0.576 / 0.235, +0.341 [+0.322, +0.360], 88% | 0.671 / 0.474, +0.197 [+0.183, +0.211], 86% | 0.695 / 0.570, +0.126 [+0.114, +0.136], 84% | DiT advantage (confirmed) |
| CLIP zero-shot class agrees | semantic | 0.417 / 0.171, +0.246 [+0.216, +0.280], 30% | 0.623 / 0.485, +0.138 [+0.104, +0.173], 23% | 0.710 / 0.628, +0.082 [+0.052, +0.114], 16% | DiT advantage (confirmed) |
| caption similarity (CLIP text) | language | 0.793 / 0.657, +0.135 [+0.127, +0.145], 81% | 0.843 / 0.782, +0.061 [+0.053, +0.070], 65% | 0.866 / 0.826, +0.040 [+0.033, +0.048], 57% | DiT advantage (confirmed) |
| CLIP score vs original's caption (relative) | language | 0.939 / 0.851, +0.088 [+0.079, +0.097], 72% | 1.000 / 0.988, +0.012 [+0.004, +0.019], 52% | 1.012 / 1.030, -0.019 [-0.026, -0.012], 40% | mixed / tie |
| detected object labels F1 | objects | 0.443 / 0.278, +0.165 [+0.136, +0.195], 43% | 0.480 / 0.400, +0.079 [+0.051, +0.106], 35% | 0.510 / 0.465, +0.044 [+0.017, +0.073], 34% | mixed / tie |
| detected boxes F1 (IoU 0.5) | objects | 0.394 / 0.232, +0.162 [+0.135, +0.190], 42% | 0.443 / 0.359, +0.084 [+0.058, +0.112], 35% | 0.471 / 0.433, +0.038 [+0.010, +0.065], 33% | mixed / tie |
| |#objects - original's| | objects | 1.555 / 1.927, +0.372 [+0.282, +0.467], 39% | 1.410 / 1.611, +0.201 [+0.108, +0.298], 34% | 1.305 / 1.476, +0.171 [+0.075, +0.279], 30% | mixed / tie |
| CLIP-IQA quality | no-reference | 0.830 / 0.321, +0.509 [+0.496, +0.522], 99% | 0.854 / 0.433, +0.422 [+0.409, +0.434], 99% | 0.860 / 0.463, +0.396 [+0.385, +0.409], 99% | DiT advantage (confirmed) |
| BRISQUE | no-reference | 19.158 / 23.752, +4.594 [+3.812, +5.422], 65% | 18.877 / 25.404, +6.527 [+5.848, +7.172], 77% | 19.311 / 26.436, +7.126 [+6.500, +7.780], 78% | DiT advantage (confirmed) |

## Distribution (precision = realism, recall / coverage = diversity of the outputs)

| SNR | system | DINOv2 P / R / D / C | CLIP P / R / D / C |
|---|---|---|---|
| -5 | dit | 0.619 / 0.745 / 0.273 / 0.478 | 0.655 / 0.180 / 0.408 / 0.304 |
| -5 | cnn | 0.359 / 0.268 / 0.106 / 0.125 | 0.236 / 0.003 / 0.141 / 0.037 |
| 0 | dit | 0.869 / 0.981 / 0.546 / 0.853 | 0.716 / 0.439 / 0.488 / 0.592 |
| 0 | cnn | 0.686 / 0.745 / 0.315 / 0.558 | 0.410 / 0.106 / 0.228 / 0.208 |
| 5 | dit | 0.944 / 0.999 / 0.655 / 0.948 | 0.790 / 0.633 / 0.600 / 0.777 |
| 5 | cnn | 0.846 / 0.937 / 0.477 / 0.798 | 0.549 / 0.198 / 0.296 / 0.387 |

## Content: on which originals does the DiT gain? (Spearman of the per-image gain with the property;
mean gain in the lowest and highest quartile of the property)

**-5 dB**

| metric | edge density | high-frequency energy | colourfulness | best classes for the DiT | worst |
|---|---|---|---|---|---|
| dreamsim | r = -0.01, +0.173 -> +0.166 | r = -0.01, +0.170 -> +0.167 | r = -0.04, +0.174 -> +0.164 | tench, golf ball, English springer | church, gas pump, cassette player |
| dino_sim | r = -0.10, +0.274 -> +0.215 | r = -0.08, +0.272 -> +0.223 | r = -0.04, +0.236 -> +0.227 | parachute, English springer, golf ball | gas pump, cassette player, church |
| clip_sim | r = -0.12, +0.137 -> +0.111 | r = -0.12, +0.138 -> +0.108 | r = +0.07, +0.115 -> +0.134 | golf ball, parachute, tench | gas pump, cassette player, chain saw |
| lpips | r = +0.23, +0.075 -> +0.111 | r = +0.19, +0.076 -> +0.105 | r = +0.10, +0.084 -> +0.099 | golf ball, English springer, tench | French horn, cassette player, chain saw |
| caption_sim | r = +0.03, +0.131 -> +0.150 | r = +0.05, +0.126 -> +0.141 | r = -0.01, +0.124 -> +0.122 | tench, golf ball, chain saw | gas pump, church, garbage truck |
| psnr | r = -0.32, -0.924 -> -1.873 | r = -0.30, -0.988 -> -1.824 | r = +0.10, -1.553 -> -1.219 | golf ball, parachute, cassette player | gas pump, chain saw, French horn |

**0 dB**

| metric | edge density | high-frequency energy | colourfulness | best classes for the DiT | worst |
|---|---|---|---|---|---|
| dreamsim | r = +0.14, +0.073 -> +0.086 | r = +0.11, +0.072 -> +0.087 | r = -0.06, +0.076 -> +0.070 | English springer, chain saw, French horn | parachute, gas pump, cassette player |
| dino_sim | r = +0.01, +0.134 -> +0.132 | r = -0.01, +0.129 -> +0.121 | r = -0.05, +0.123 -> +0.111 | English springer, chain saw, parachute | garbage truck, gas pump, cassette player |
| clip_sim | r = +0.01, +0.083 -> +0.080 | r = -0.03, +0.086 -> +0.076 | r = +0.10, +0.067 -> +0.095 | church, English springer, parachute | chain saw, cassette player, gas pump |
| lpips | r = +0.47, +0.052 -> +0.105 | r = +0.36, +0.055 -> +0.095 | r = +0.09, +0.068 -> +0.078 | English springer, tench, church | French horn, parachute, cassette player |
| caption_sim | r = +0.08, +0.044 -> +0.066 | r = +0.06, +0.049 -> +0.074 | r = +0.04, +0.050 -> +0.067 | French horn, church, chain saw | gas pump, English springer, cassette player |
| psnr | r = -0.32, -1.426 -> -2.210 | r = -0.31, -1.460 -> -2.217 | r = +0.22, -2.119 -> -1.630 | parachute, golf ball, tench | chain saw, garbage truck, French horn |

**5 dB**

| metric | edge density | high-frequency energy | colourfulness | best classes for the DiT | worst |
|---|---|---|---|---|---|
| dreamsim | r = +0.20, +0.048 -> +0.065 | r = +0.16, +0.046 -> +0.063 | r = +0.02, +0.052 -> +0.055 | chain saw, English springer, French horn | golf ball, gas pump, cassette player |
| dino_sim | r = -0.05, +0.094 -> +0.086 | r = -0.05, +0.095 -> +0.081 | r = +0.03, +0.080 -> +0.087 | English springer, chain saw, parachute | cassette player, church, gas pump |
| clip_sim | r = +0.04, +0.060 -> +0.062 | r = -0.01, +0.062 -> +0.058 | r = +0.10, +0.048 -> +0.074 | church, English springer, tench | cassette player, golf ball, gas pump |
| lpips | r = +0.59, +0.049 -> +0.112 | r = +0.44, +0.050 -> +0.098 | r = +0.08, +0.069 -> +0.078 | English springer, church, tench | French horn, parachute, cassette player |
| caption_sim | r = +0.03, +0.041 -> +0.051 | r = +0.03, +0.040 -> +0.047 | r = -0.03, +0.048 -> +0.040 | French horn, church, chain saw | gas pump, English springer, golf ball |
| psnr | r = -0.37, -1.476 -> -2.290 | r = -0.36, -1.534 -> -2.318 | r = +0.26, -2.152 -> -1.682 | parachute, golf ball, tench | chain saw, garbage truck, French horn |

## Captions where the two systems disagree most (0 dB)

**dit_better**

- [church] original: *there is a large building with a clock on the front of it* | DiT: *there is a large building with a clock tower in the middle of a city* (0.94) | CNN: *painting of a church at night with a horse and carriage in the foreground* (0.35)
- [gas pump] original: *there is a yellow gas pump sitting in front of a gas station* | DiT: *there is a yellow gas pump sitting on the side of the road* (0.91) | CNN: *painting of a clock tower with a flag flying in the background* (0.36)
- [chain saw] original: *a chainsaw with a red handle on a white background* | DiT: *the chainsaw is sitting on a white surface with a red handle* (0.87) | CNN: *there is a picture of a woman ' s shoe on top of a computer keyboard* (0.39)
- [gas pump] original: *there is a red and white gas pump sitting next to a black and white motorcycle* | DiT: *there is a red and white gas pump sitting next to a black and white motorcycle* (1.00) | CNN: *there is a painting of a gas station with a clock on it* (0.53)
- [chain saw] original: *there is a chainsaw that is sitting on a log in the woods* | DiT: *there is a chainsaw sitting on top of a log in the woods* (0.96) | CNN: *painting of a man sitting on a dirt bike with a wooden spoon in his hand* (0.49)
- [golf ball] original: *there is a red golf ball on a green surface with a tree in the background* | DiT: *there is a red ball on a green surface with a tree in the background* (0.93) | CNN: *there is a blurry image of a person throwing a ball* (0.51)
- [parachute] original: *there is a picture of a person parasailing in the sky* | DiT: *there is a person that is parasailing in the sky with a parachute* (0.95) | CNN: *there is a picture of a picture of a computer mouse on a wall* (0.53)
- [French horn] original: *there are a lot of shirtless men playing a game of frisbee* | DiT: *there are a lot of shirtless men playing a game of frisbee* (1.00) | CNN: *there are a lot of people that are walking around in the grass* (0.59)

**cnn_better**

- [French horn] original: *blond woman playing a brass instrument in a dark room with a black background* | DiT: *there is a woman that is holding a french horn in her hand* (0.35) | CNN: *painting of a woman playing a french horn in a dark room* (0.71)
- [gas pump] original: *there are two old gas pumps behind a chain link fence* | DiT: *there is a fire hydrant that has been set on the side of the road* (0.45) | CNN: *there are two old gas pumps sitting next to each other on the side of the road* (0.77)
- [chain saw] original: *there is a woman that is cutting a pumpkin with a chainsaw* | DiT: *there is a man that is standing in front of a large loaf of bread* (0.53) | CNN: *there is a man that is cutting a large pumpkin on a table* (0.83)
- [English springer] original: *there are five puppies laying on a brick wall in the grass* | DiT: *several black and white dogs sitting on top of a brick wall* (0.62) | CNN: *there are four puppies laying on top of a brick wall* (0.92)
- [chain saw] original: *doctors in blue scrub suits are performing surgery in an operating room* | DiT: *there is a man and a woman that are standing in a bus* (0.57) | CNN: *there are two surgeons working on a patient in an operating room* (0.86)
- [gas pump] original: *this is a picture of a gas pump in a parking lot* | DiT: *there is a black cat sitting in front of a vending machine* (0.51) | CNN: *there is a gas pump with a clock on the side of it* (0.80)
- [gas pump] original: *there is a rusted gas pump sitting in front of a gas station* | DiT: *there is a small building with a sign on the side of the road* (0.55) | CNN: *there is an old gas pump sitting in the middle of a field* (0.83)
- [cassette player] original: *an image of a black and silver cd player on a white background* | DiT: *there is a cd player that is sitting on top of a table* (0.53) | CNN: *this is an image of a cd player on a white background* (0.81)

**random**

- [English springer] original: *there are two dogs playing with each other in a cardboard box* | DiT: *there are two dogs that are playing with each other in a box* (0.95) | CNN: *there are two dogs that are laying down together on the floor* (0.75)
- [English springer] original: *there are five puppies laying on a brick wall in the grass* | DiT: *several black and white dogs sitting on top of a brick wall* (0.62) | CNN: *there are four puppies laying on top of a brick wall* (0.92)
- [English springer] original: *there is a brown and white dog playing with a ball in the grass* | DiT: *there is a dog that is standing in the grass with a frisbee in its mouth* (0.81) | CNN: *there are two dogs playing with a frisbee in the grass* (0.85)
- [garbage truck] original: *there is a garbage truck that is parked on the side of the road* | DiT: *there is a garbage truck that is parked on the side of the road* (1.00) | CNN: *there is a truck that is parked on the side of the road* (0.92)
- [church] original: *there is a picture of a cemetery with a church in the background* | DiT: *there are two headstones in front of a church with a sky background* (0.78) | CNN: *there is a painting of a building with a clock on the top of it* (0.62)
- [church] original: *there is a very tall building with a clock on the top of it* | DiT: *there is a very tall building with a steeple and a clock on it* (0.95) | CNN: *this is an image of a large cathedral with a clock on it* (0.80)
