This is a demonstration in a made world, not evidence about people.

# C · How much of a mode survives sampling?

**DESCRIPTIVE ONLY.** The reference gate passed.

At noise 1 with 80 consecutive readings, the test detected modes in 200 of 200 own panels and 200 of 200 crowd panels. It also called 0 of 200 smooth panels and 0 of 200 independent panels. Each of these last two counts must be at most 20. There is no minimum recovery count.

The switching autoregression has three states. Its static rival has six mixture components. Both choices came from [160 excluded panels](../../../results/v37/C_PILOTS.json). The switching model has to gain more than .005 nats per step against each rival, including the smooth autoregression. Each paired lower limit must also exceed zero. Every panel supplied 400 fit sequences and 100 held sequences. The intervals use 2,000 paired draws of the complete held sequences.

## Reference

The first four counts give detected panels over all panels. The last two give correct classifications among detected panels with an observed handover statistic. A dash marks no usable denominator. The classifier calls crowd above .29461748943207977.

|Noise|Every k steps|Readings|Own|Crowd|Smooth|None|Own right|Crowd right|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1.0|1|80|200/200|200/200|0/200|0/200|159/200|99/200|

### What the reader saw on labelled panels

Each entry gives the mean and its panel count. Entropy measures balance between urgent entries. Fragile stay compares high with low demand from the other readings. Handover is the share of exits where the incoming reading had risen while the outgoing reading had held or risen.

|Noise|k|Readings|World|Entry entropy|Fragile stay difference|Handover|
|---:|---:|---:|---|---:|---:|---:|
|1.0|1|80|own|0.9998 (200)|0.0881 (200)|0.2920 (200)|
|1.0|1|80|crowd|0.9998 (200)|0.1453 (200)|0.2946 (200)|

## Sampling map

Each setting uses 20 fresh panels per world. The map includes the reference setting on new streams. Keep its denominator separate.

|Noise|Every k steps|Readings|Own|Crowd|Smooth|None|Own right|Crowd right|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0.5|1|20|20/20|20/20|0/20|0/20|20/20|1/20|
|0.5|1|40|20/20|20/20|0/20|0/20|20/20|0/20|
|0.5|1|80|20/20|20/20|0/20|0/20|20/20|0/20|
|0.5|1|200|20/20|20/20|0/20|0/20|20/20|0/20|
|0.5|10|20|20/20|20/20|0/20|0/20|6/20|4/20|
|0.5|10|40|20/20|20/20|0/20|0/20|0/20|1/20|
|0.5|10|80|20/20|20/20|0/20|0/20|1/20|1/20|
|0.5|10|200|20/20|20/20|0/20|0/20|0/20|0/20|
|0.5|40|20|18/20|20/20|0/20|0/20|0/18|20/20|
|0.5|40|40|20/20|20/20|0/20|0/20|0/20|20/20|
|0.5|40|80|20/20|20/20|0/20|0/20|0/20|20/20|
|0.5|40|200|20/20|20/20|0/20|0/20|0/20|20/20|
|1.0|1|20|20/20|20/20|0/20|0/20|14/20|12/20|
|1.0|1|40|20/20|20/20|0/20|0/20|16/20|8/20|
|1.0|1|80|20/20|20/20|0/20|0/20|18/20|9/20|
|1.0|1|200|20/20|20/20|0/20|0/20|20/20|10/20|
|1.0|10|20|20/20|20/20|0/20|0/20|0/20|20/20|
|1.0|10|40|20/20|20/20|0/20|0/20|0/20|20/20|
|1.0|10|80|20/20|20/20|0/20|0/20|0/20|20/20|
|1.0|10|200|20/20|20/20|0/20|0/20|0/20|20/20|
|1.0|40|20|20/20|20/20|0/20|0/20|0/20|20/20|
|1.0|40|40|20/20|20/20|0/20|0/20|0/20|20/20|
|1.0|40|80|20/20|20/20|0/20|0/20|0/20|20/20|
|1.0|40|200|20/20|20/20|0/20|0/20|0/20|20/20|
|2.0|1|20|9/20|5/20|0/20|0/20|0/9|5/5|
|2.0|1|40|18/20|11/20|0/20|0/20|0/18|11/11|
|2.0|1|80|19/20|19/20|0/20|0/20|0/19|19/19|
|2.0|1|200|20/20|20/20|0/20|0/20|0/20|20/20|
|2.0|10|20|6/20|4/20|0/20|0/20|0/6|4/4|
|2.0|10|40|18/20|11/20|0/20|0/20|0/18|11/11|
|2.0|10|80|20/20|20/20|0/20|0/20|0/20|20/20|
|2.0|10|200|20/20|20/20|0/20|0/20|0/20|20/20|
|2.0|40|20|7/20|17/20|0/20|0/20|0/7|17/17|
|2.0|40|40|19/20|20/20|0/20|0/20|0/19|20/20|
|2.0|40|80|20/20|20/20|0/20|0/20|0/20|20/20|
|2.0|40|200|20/20|20/20|0/20|0/20|0/20|20/20|

## Conditional features by setting

|Noise|k|Readings|World|Entry entropy|Fragile stay difference|Handover|
|---:|---:|---:|---|---:|---:|---:|
|0.5|1|20|own|0.9992 (20)|0.0850 (20)|0.2797 (20)|
|0.5|1|20|crowd|0.9992 (20)|0.1453 (20)|0.2782 (20)|
|0.5|1|40|own|0.9997 (20)|0.0813 (20)|0.2784 (20)|
|0.5|1|40|crowd|0.9994 (20)|0.1426 (20)|0.2750 (20)|
|0.5|1|80|own|0.9997 (20)|0.0931 (20)|0.2792 (20)|
|0.5|1|80|crowd|0.9997 (20)|0.1443 (20)|0.2755 (20)|
|0.5|1|200|own|0.9999 (20)|0.0944 (20)|0.2777 (20)|
|0.5|1|200|crowd|0.9999 (20)|0.1415 (20)|0.2764 (20)|
|0.5|10|20|own|0.9997 (20)|0.1936 (20)|0.3006 (20)|
|0.5|10|20|crowd|0.9997 (20)|0.3242 (20)|0.2905 (20)|
|0.5|10|40|own|0.9998 (20)|0.2017 (20)|0.3015 (20)|
|0.5|10|40|crowd|0.9998 (20)|0.3291 (20)|0.2889 (20)|
|0.5|10|80|own|0.9999 (20)|0.2047 (20)|0.2992 (20)|
|0.5|10|80|crowd|0.9999 (20)|0.3265 (20)|0.2879 (20)|
|0.5|10|200|own|1.0000 (20)|0.2119 (20)|0.2996 (20)|
|0.5|10|200|crowd|1.0000 (20)|0.3206 (20)|0.2866 (20)|
|0.5|40|20|own|0.9996 (18)|0.0400 (18)|0.3784 (18)|
|0.5|40|20|crowd|0.9996 (20)|0.3331 (20)|0.3363 (20)|
|0.5|40|40|own|0.9999 (20)|0.0386 (20)|0.3762 (20)|
|0.5|40|40|crowd|0.9998 (20)|0.3367 (20)|0.3341 (20)|
|0.5|40|80|own|0.9999 (20)|0.0366 (20)|0.3771 (20)|
|0.5|40|80|crowd|0.9999 (20)|0.3390 (20)|0.3321 (20)|
|0.5|40|200|own|0.9999 (20)|0.0451 (20)|0.3776 (20)|
|0.5|40|200|crowd|1.0000 (20)|0.3378 (20)|0.3325 (20)|
|1.0|1|20|own|0.9996 (20)|0.0832 (20)|0.2928 (20)|
|1.0|1|20|crowd|0.9994 (20)|0.1500 (20)|0.2996 (20)|
|1.0|1|40|own|0.9997 (20)|0.0923 (20)|0.2923 (20)|
|1.0|1|40|crowd|0.9997 (20)|0.1464 (20)|0.2943 (20)|
|1.0|1|80|own|0.9998 (20)|0.0902 (20)|0.2914 (20)|
|1.0|1|80|crowd|0.9998 (20)|0.1473 (20)|0.2952 (20)|
|1.0|1|200|own|0.9999 (20)|0.0941 (20)|0.2898 (20)|
|1.0|1|200|crowd|0.9999 (20)|0.1468 (20)|0.2944 (20)|
|1.0|10|20|own|0.9997 (20)|0.1275 (20)|0.3206 (20)|
|1.0|10|20|crowd|0.9997 (20)|0.2353 (20)|0.3122 (20)|
|1.0|10|40|own|0.9999 (20)|0.1429 (20)|0.3205 (20)|
|1.0|10|40|crowd|0.9999 (20)|0.2421 (20)|0.3093 (20)|
|1.0|10|80|own|0.9999 (20)|0.1449 (20)|0.3184 (20)|
|1.0|10|80|crowd|0.9999 (20)|0.2465 (20)|0.3092 (20)|
|1.0|10|200|own|1.0000 (20)|0.1540 (20)|0.3192 (20)|
|1.0|10|200|crowd|0.9999 (20)|0.2510 (20)|0.3088 (20)|
|1.0|40|20|own|0.9995 (20)|0.0522 (20)|0.3577 (20)|
|1.0|40|20|crowd|0.9996 (20)|0.2667 (20)|0.3304 (20)|
|1.0|40|40|own|0.9999 (20)|0.0400 (20)|0.3574 (20)|
|1.0|40|40|crowd|0.9998 (20)|0.2664 (20)|0.3274 (20)|
|1.0|40|80|own|0.9999 (20)|0.0480 (20)|0.3572 (20)|
|1.0|40|80|crowd|0.9999 (20)|0.2669 (20)|0.3274 (20)|
|1.0|40|200|own|1.0000 (20)|0.0505 (20)|0.3586 (20)|
|1.0|40|200|crowd|0.9999 (20)|0.2655 (20)|0.3275 (20)|
|2.0|1|20|own|0.9995 (9)|0.0419 (9)|0.3099 (9)|
|2.0|1|20|crowd|0.9994 (5)|0.0880 (5)|0.3122 (5)|
|2.0|1|40|own|0.9998 (18)|0.0441 (18)|0.3135 (18)|
|2.0|1|40|crowd|0.9997 (11)|0.1152 (11)|0.3144 (11)|
|2.0|1|80|own|0.9999 (19)|0.0443 (19)|0.3125 (19)|
|2.0|1|80|crowd|0.9999 (19)|0.1043 (19)|0.3137 (19)|
|2.0|1|200|own|0.9999 (20)|0.0447 (20)|0.3124 (20)|
|2.0|1|200|crowd|1.0000 (20)|0.1136 (20)|0.3133 (20)|
|2.0|10|20|own|0.9994 (6)|0.0537 (6)|0.3295 (6)|
|2.0|10|20|crowd|1.0000 (4)|0.1565 (4)|0.3270 (4)|
|2.0|10|40|own|0.9999 (18)|0.0569 (18)|0.3294 (18)|
|2.0|10|40|crowd|0.9998 (11)|0.1539 (11)|0.3242 (11)|
|2.0|10|80|own|1.0000 (20)|0.0647 (20)|0.3281 (20)|
|2.0|10|80|crowd|0.9999 (20)|0.1662 (20)|0.3225 (20)|
|2.0|10|200|own|1.0000 (20)|0.0669 (20)|0.3287 (20)|
|2.0|10|200|crowd|1.0000 (20)|0.1669 (20)|0.3226 (20)|
|2.0|40|20|own|0.9995 (7)|0.0323 (7)|0.3451 (7)|
|2.0|40|20|crowd|0.9995 (17)|0.1694 (17)|0.3282 (17)|
|2.0|40|40|own|0.9998 (19)|0.0269 (19)|0.3420 (19)|
|2.0|40|40|crowd|0.9998 (20)|0.1786 (20)|0.3281 (20)|
|2.0|40|80|own|0.9999 (20)|0.0292 (20)|0.3416 (20)|
|2.0|40|80|crowd|0.9999 (20)|0.1778 (20)|0.3279 (20)|
|2.0|40|200|own|1.0000 (20)|0.0340 (20)|0.3421 (20)|
|2.0|40|200|crowd|1.0000 (20)|0.1797 (20)|0.3278 (20)|

## What follows from the build

In own, a mode holds until its cue subsides. In crowd, a competing need can interrupt it. The handover measure tracks this distinction by construction at low noise and fine sampling. The number of detectable panels depends on observation and model fit. The count of fitted states cannot establish the world's true number of modes.

## Evidence

[C1 reconstructed counts](../../../results/v37/C1_AUDIT.json) cover 800 panels, 968.66 worker CPU seconds including replay and 7.17 audit CPU seconds. SHA-256 `89b4d35e7ff21d27b5cee1211bdc3d8a043cf248f91902d02e0b0882036ec62e`.

[C2 reconstructed counts](../../../results/v37/C2_AUDIT.json) cover 2,880 panels, 3865.36 worker CPU seconds including replay and 18.16 audit CPU seconds. SHA-256 `552defd8c8afa91bfac1c50e2fb4ac30c6e10bc9a73d0d45854ae0deb03aa31b`.
