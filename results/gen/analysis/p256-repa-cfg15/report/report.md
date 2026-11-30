# What the DiT does better than the converged CNN (exploratory)

Protocol fixed before computing (month plan, 22 Nov). Positive differences favour the DiT. A metric
counts as a DiT advantage only if its paired 95% interval favours the DiT on both the exploration
(even) and confirmation (odd) halves at 0 and +5 dB.

![effects](semantic_effects.png)

| metric | group | -5 dB: DiT / CNN, diff [95%], win rate | 0 dB: DiT / CNN, diff [95%], win rate | 5 dB: DiT / CNN, diff [95%], win rate | verdict |
|---|---|---|---|---|---|
| PSNR (dB) | pixel | 16.744 / 18.462, -1.718 [-1.792, -1.648], 6% | 19.062 / 21.288, -2.225 [-2.275, -2.178], 1% | 20.340 / 22.787, -2.447 [-2.499, -2.396], 1% | CNN advantage (confirmed) |
| LPIPS-Alex | perceptual | 0.319 / 0.402, +0.083 [+0.080, +0.086], 95% | 0.223 / 0.288, +0.065 [+0.062, +0.068], 94% | 0.180 / 0.246, +0.066 [+0.063, +0.069], 95% | DiT advantage (confirmed) |
| DISTS | perceptual | 0.221 / 0.266, +0.046 [+0.044, +0.047], 94% | 0.179 / 0.200, +0.021 [+0.020, +0.022], 83% | 0.158 / 0.172, +0.015 [+0.013, +0.016], 79% | DiT advantage (confirmed) |
| DreamSim (human-aligned) | perceptual | 0.279 / 0.432, +0.153 [+0.147, +0.159], 95% | 0.171 / 0.234, +0.063 [+0.060, +0.066], 90% | 0.131 / 0.172, +0.042 [+0.039, +0.044], 87% | DiT advantage (confirmed) |
| DINOv2 cosine | semantic | 0.481 / 0.297, +0.185 [+0.173, +0.196], 85% | 0.685 / 0.604, +0.081 [+0.072, +0.090], 74% | 0.770 / 0.720, +0.050 [+0.043, +0.057], 72% | DiT advantage (confirmed) |
| DINOv2 retrieval top-1 | semantic | 0.606 / 0.254, +0.352 [+0.315, +0.388], 41% | 0.922 / 0.826, +0.096 [+0.071, +0.120], 14% | 0.973 / 0.941, +0.032 [+0.016, +0.047], 5% | DiT advantage (confirmed) |
| CLIP L/14 cosine | semantic | 0.727 / 0.623, +0.104 [+0.100, +0.109], 94% | 0.791 / 0.729, +0.061 [+0.057, +0.066], 80% | 0.826 / 0.785, +0.040 [+0.036, +0.045], 74% | DiT advantage (confirmed) |
| CLIP retrieval top-1 | semantic | 0.119 / 0.011, +0.108 [+0.090, +0.128], 11% | 0.320 / 0.158, +0.162 [+0.134, +0.191], 20% | 0.512 / 0.367, +0.145 [+0.112, +0.180], 23% | DiT advantage (confirmed) |
| ImageNet-1k top-1 agrees with original | semantic | 0.760 / 0.464, +0.296 [+0.264, +0.330], 34% | 0.874 / 0.794, +0.080 [+0.056, +0.104], 12% | 0.911 / 0.880, +0.031 [+0.012, +0.050], 6% | DiT advantage (confirmed) |
| ImageNet-1k top-5 overlap | semantic | 0.541 / 0.311, +0.229 [+0.212, +0.246], 67% | 0.675 / 0.546, +0.129 [+0.114, +0.144], 53% | 0.724 / 0.642, +0.082 [+0.067, +0.096], 41% | DiT advantage (confirmed) |
| ImageNet-1k JS divergence | semantic | 0.113 / 0.284, +0.170 [+0.158, +0.182], 86% | 0.051 / 0.113, +0.063 [+0.055, +0.071], 86% | 0.031 / 0.062, +0.031 [+0.026, +0.036], 83% | DiT advantage (confirmed) |
| prob. of the original's ImageNet class | semantic | 0.553 / 0.235, +0.318 [+0.299, +0.337], 86% | 0.661 / 0.474, +0.186 [+0.172, +0.201], 85% | 0.686 / 0.570, +0.117 [+0.105, +0.128], 81% | DiT advantage (confirmed) |
| CLIP zero-shot class agrees | semantic | 0.359 / 0.171, +0.188 [+0.157, +0.219], 24% | 0.560 / 0.485, +0.075 [+0.041, +0.106], 18% | 0.661 / 0.628, +0.033 [+0.005, +0.063], 13% | mixed / tie |
| caption similarity (CLIP text) | language | 0.776 / 0.657, +0.119 [+0.110, +0.128], 79% | 0.831 / 0.782, +0.049 [+0.041, +0.057], 59% | 0.857 / 0.826, +0.032 [+0.024, +0.039], 55% | DiT advantage (confirmed) |
| CLIP score vs original's caption (relative) | language | 0.919 / 0.851, +0.068 [+0.060, +0.076], 68% | 0.986 / 0.988, -0.002 [-0.009, +0.006], 49% | 1.008 / 1.030, -0.022 [-0.029, -0.016], 38% | mixed / tie |
| detected object labels F1 | objects | 0.387 / 0.278, +0.109 [+0.082, +0.136], 37% | 0.467 / 0.400, +0.067 [+0.040, +0.093], 32% | 0.493 / 0.465, +0.028 [+0.000, +0.054], 31% | mixed / tie |
| detected boxes F1 (IoU 0.5) | objects | 0.338 / 0.232, +0.106 [+0.079, +0.135], 36% | 0.421 / 0.359, +0.063 [+0.037, +0.089], 31% | 0.449 / 0.433, +0.017 [-0.008, +0.043], 29% | mixed / tie |
| |#objects - original's| | objects | 1.670 / 1.927, +0.257 [+0.165, +0.347], 35% | 1.388 / 1.611, +0.223 [+0.132, +0.317], 33% | 1.389 / 1.476, +0.087 [+0.001, +0.181], 29% | mixed / tie |
| CLIP-IQA quality | no-reference | 0.825 / 0.321, +0.504 [+0.490, +0.517], 99% | 0.856 / 0.433, +0.424 [+0.411, +0.435], 99% | 0.860 / 0.463, +0.396 [+0.384, +0.409], 99% | DiT advantage (confirmed) |
| BRISQUE | no-reference | 19.019 / 23.752, +4.733 [+3.946, +5.535], 66% | 18.379 / 25.404, +7.025 [+6.345, +7.693], 77% | 18.534 / 26.436, +7.902 [+7.249, +8.540], 81% | DiT advantage (confirmed) |

## Distribution (precision = realism, recall / coverage = diversity of the outputs)

| SNR | system | DINOv2 P / R / D / C | CLIP P / R / D / C |
|---|---|---|---|
| -5 | dit | 0.547 / 0.639 / 0.216 / 0.349 | 0.643 / 0.130 / 0.332 / 0.201 |
| -5 | cnn | 0.359 / 0.268 / 0.106 / 0.125 | 0.236 / 0.003 / 0.141 / 0.037 |
| 0 | dit | 0.802 / 0.936 / 0.452 / 0.769 | 0.659 / 0.332 / 0.446 / 0.475 |
| 0 | cnn | 0.686 / 0.745 / 0.315 / 0.558 | 0.410 / 0.106 / 0.228 / 0.208 |
| 5 | dit | 0.908 / 0.994 / 0.611 / 0.918 | 0.744 / 0.525 / 0.518 / 0.680 |
| 5 | cnn | 0.846 / 0.937 / 0.477 / 0.798 | 0.549 / 0.198 / 0.296 / 0.387 |

## Content: on which originals does the DiT gain? (Spearman of the per-image gain with the property;
mean gain in the lowest and highest quartile of the property)

**-5 dB**

| metric | edge density | high-frequency energy | colourfulness | best classes for the DiT | worst |
|---|---|---|---|---|---|
| dreamsim | r = +0.03, +0.146 -> +0.146 | r = +0.02, +0.144 -> +0.150 | r = -0.02, +0.146 -> +0.145 | tench, English springer, golf ball | parachute, gas pump, cassette player |
| dino_sim | r = -0.06, +0.202 -> +0.165 | r = -0.04, +0.196 -> +0.173 | r = -0.04, +0.178 -> +0.171 | parachute, English springer, tench | chain saw, church, cassette player |
| clip_sim | r = -0.06, +0.109 -> +0.094 | r = -0.07, +0.109 -> +0.090 | r = +0.08, +0.092 -> +0.114 | tench, parachute, garbage truck | gas pump, cassette player, chain saw |
| lpips | r = +0.25, +0.063 -> +0.101 | r = +0.19, +0.065 -> +0.094 | r = +0.12, +0.072 -> +0.088 | golf ball, English springer, garbage truck | French horn, cassette player, chain saw |
| caption_sim | r = -0.00, +0.120 -> +0.125 | r = +0.01, +0.113 -> +0.122 | r = -0.04, +0.113 -> +0.098 | tench, French horn, golf ball | garbage truck, church, gas pump |
| psnr | r = -0.22, -1.275 -> -1.948 | r = -0.22, -1.301 -> -2.010 | r = +0.15, -1.825 -> -1.404 | golf ball, parachute, tench | gas pump, chain saw, French horn |

**0 dB**

| metric | edge density | high-frequency energy | colourfulness | best classes for the DiT | worst |
|---|---|---|---|---|---|
| dreamsim | r = +0.15, +0.058 -> +0.072 | r = +0.12, +0.056 -> +0.072 | r = -0.01, +0.059 -> +0.059 | English springer, chain saw, French horn | parachute, gas pump, cassette player |
| dino_sim | r = -0.01, +0.094 -> +0.086 | r = +0.00, +0.085 -> +0.082 | r = +0.00, +0.068 -> +0.073 | English springer, parachute, chain saw | garbage truck, gas pump, cassette player |
| clip_sim | r = +0.01, +0.062 -> +0.063 | r = -0.01, +0.063 -> +0.061 | r = +0.14, +0.045 -> +0.077 | church, parachute, English springer | golf ball, cassette player, gas pump |
| lpips | r = +0.48, +0.038 -> +0.093 | r = +0.38, +0.038 -> +0.083 | r = +0.09, +0.056 -> +0.066 | English springer, garbage truck, church | French horn, parachute, cassette player |
| caption_sim | r = +0.05, +0.041 -> +0.053 | r = +0.03, +0.047 -> +0.057 | r = +0.09, +0.027 -> +0.056 | French horn, church, tench | gas pump, English springer, cassette player |
| psnr | r = -0.17, -1.972 -> -2.349 | r = -0.20, -1.942 -> -2.400 | r = +0.21, -2.372 -> -1.972 | parachute, golf ball, tench | gas pump, garbage truck, French horn |

**5 dB**

| metric | edge density | high-frequency energy | colourfulness | best classes for the DiT | worst |
|---|---|---|---|---|---|
| dreamsim | r = +0.22, +0.032 -> +0.053 | r = +0.19, +0.031 -> +0.050 | r = +0.04, +0.037 -> +0.043 | English springer, chain saw, French horn | golf ball, gas pump, cassette player |
| dino_sim | r = -0.01, +0.051 -> +0.057 | r = -0.02, +0.051 -> +0.050 | r = +0.05, +0.040 -> +0.059 | English springer, parachute, tench | golf ball, cassette player, gas pump |
| clip_sim | r = +0.07, +0.037 -> +0.046 | r = +0.05, +0.037 -> +0.043 | r = +0.13, +0.030 -> +0.060 | church, English springer, parachute | cassette player, golf ball, gas pump |
| lpips | r = +0.60, +0.033 -> +0.099 | r = +0.45, +0.035 -> +0.085 | r = +0.08, +0.057 -> +0.064 | English springer, church, tench | golf ball, parachute, cassette player |
| caption_sim | r = +0.06, +0.030 -> +0.045 | r = +0.05, +0.025 -> +0.045 | r = -0.02, +0.031 -> +0.029 | chain saw, French horn, tench | English springer, gas pump, golf ball |
| psnr | r = -0.16, -2.179 -> -2.557 | r = -0.17, -2.217 -> -2.622 | r = +0.26, -2.643 -> -2.171 | parachute, golf ball, tench | chain saw, garbage truck, French horn |

## Captions where the two systems disagree most (0 dB)

**dit_better**

- [church] original: *there is a large building with a clock on the front of it* | DiT: *there is a large building with a clock tower in the middle of the street* (0.92) | CNN: *painting of a church at night with a horse and carriage in the foreground* (0.35)
- [gas pump] original: *there is a yellow gas pump sitting in front of a gas station* | DiT: *there is a yellow and black gas pump in front of a building* (0.89) | CNN: *painting of a clock tower with a flag flying in the background* (0.36)
- [tench] original: *there is a fish that is standing in the water with it ' s mouth open* | DiT: *there is a fish that is standing in the water with it ' s mouth open* (1.00) | CNN: *there is a blurry photo of a yellow fire hydrant in the grass* (0.52)
- [chain saw] original: *there is a chainsaw that is sitting on a log in the woods* | DiT: *there is a chainsaw sitting on top of a log in the woods* (0.96) | CNN: *painting of a man sitting on a dirt bike with a wooden spoon in his hand* (0.49)
- [tench] original: *there is a man kneeling in the grass holding a fish* | DiT: *there is a man kneeling in the grass holding a large fish* (0.98) | CNN: *there is a blurry photo of a woman sitting on a bench* (0.53)
- [parachute] original: *there is a picture of a person parasailing in the sky* | DiT: *there is a person that is parasailing in the sky* (0.96) | CNN: *there is a picture of a picture of a computer mouse on a wall* (0.53)
- [golf ball] original: *there is a red golf ball on a green surface with a tree in the background* | DiT: *there is a red ball sitting on a green surface with a tree in the background* (0.92) | CNN: *there is a blurry image of a person throwing a ball* (0.51)
- [parachute] original: *there is a man that is flying a large kite in the sky* | DiT: *there is a man that is flying a large kite in the sky* (1.00) | CNN: *brightly colored kites flying in the blue sky above a beach* (0.58)

**cnn_better**

- [gas pump] original: *there is a blue gas pump with a sign on it* | DiT: *this is an image of a blue and black bus parked in a parking lot* (0.53) | CNN: *this is a picture of a blue gas pump with a sign on it* (0.92)
- [French horn] original: *there is a close up of a brass instrument on a black background* | DiT: *there is a person holding a gold french horn in their hand* (0.64) | CNN: *there is a close up of a brass instrument with a black background* (0.98)
- [English springer] original: *there is a dog that is laying down with its tongue hanging out* | DiT: *there is a black and white dog with a red collar laying on a couch* (0.67) | CNN: *there is a dog that is laying down with its tongue hanging out* (1.00)
- [parachute] original: *there are many parachutes flying in the sky with smoke coming out of them* | DiT: *several people in red jackets are flying in formation in the sky* (0.69) | CNN: *there are many parachutes flying in the sky with smoke coming out of them* (1.00)
- [English springer] original: *there is a brown and white dog standing on a dirt path* | DiT: *there is a dog that is sitting in the grass with a frisbee in its mouth* (0.59) | CNN: *there is a dog that is standing on a dirt road* (0.88)
- [chain saw] original: *there is a man that is holding a chainsaw in his hand* | DiT: *there is a woman sitting on the floor with a box of candy* (0.57) | CNN: *there is a man that is holding a knife in his hand* (0.86)
- [gas pump] original: *this is an image of a gas pump with a sign on it* | DiT: *there is a vending machine that has a lot of money on it* (0.63) | CNN: *this is an image of a gas pump at a gas station* (0.92)
- [golf ball] original: *there is a person holding a doughnut in their hand* | DiT: *there is a person holding a piece of tin foil in their hand* (0.72) | CNN: *there is a person holding a doughnut in their hand* (1.00)

**random**

- [English springer] original: *there are two dogs playing with each other in a cardboard box* | DiT: *there are two dogs that are playing with each other in a box* (0.95) | CNN: *there are two dogs that are laying down together on the floor* (0.75)
- [English springer] original: *there are five puppies laying on a brick wall in the grass* | DiT: *several black and white dogs laying on top of a brick wall* (0.71) | CNN: *there are four puppies laying on top of a brick wall* (0.92)
- [English springer] original: *there is a brown and white dog playing with a ball in the grass* | DiT: *there is a dog that is standing in the grass with a frisbee in it ' s mouth* (0.81) | CNN: *there are two dogs playing with a frisbee in the grass* (0.85)
- [garbage truck] original: *there is a garbage truck that is parked on the side of the road* | DiT: *there is a garbage truck that is parked on the side of the road* (1.00) | CNN: *there is a truck that is parked on the side of the road* (0.92)
- [church] original: *there is a picture of a cemetery with a church in the background* | DiT: *there is a picture of a cemetery with a church in the background* (1.00) | CNN: *there is a painting of a building with a clock on the top of it* (0.62)
- [church] original: *there is a very tall building with a clock on the top of it* | DiT: *there is a very tall building with a clock on the front of it* (0.99) | CNN: *this is an image of a large cathedral with a clock on it* (0.80)
