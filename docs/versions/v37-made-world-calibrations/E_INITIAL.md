This is a demonstration in a made world, not evidence about people.

# E · First control check

**First instrument held.** The original 190,800 panels were generated in full. Twenty-eight controls had incomplete intervals, all at 5,000 incidents. None exceeded 20 false calls. A missing call cannot count as a negative one. The [single repair](E_DIAGNOSIS.md) keeps the requirement of 200 available panels in every gated cell. These are the initial counts only.

The [original plan](../../../results/v37/plans/E.json) has 954 settings. The [archive check](../../../results/v37/E_AUDIT.json) compared 9,540 original and replay pairs, their recorded decisions and the saved cell totals. It includes the regenerated batches listed in the [outage record](RECOVERY.md). The original values lost during that event cannot be checked individually.

Recorded worker time was 53685.21875 CPU seconds. The earlier lost receipts add 30.43750 once, giving 53715.65625 before 65.07812 seconds for this separate audit. Cost for the interrupted partial attempt is unknown.

## All incomplete controls

Indices start at zero. Median gap is in hours. Shift size and mirroring are input values. Direct means fading inside direct replies. Band means fading with separate reply-length coefficients. The style law has a constant shift. Variable means that mirroring changes with gap but nothing fades.

|Index|World|Endpoint|Writers|Median gap|Mirroring input|Shift|Available|Missing|Calls|
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
|426|direct|direct|1000|1|0.3|0.5|84|116|3|
|430|direct|direct|1000|24|0.3|0.5|198|2|6|
|446|direct|direct|1000|1|0.3|0.25|69|131|4|
|447|direct|direct|1000|1|0.3|1.0|81|119|1|
|457|direct|direct|1000|24|0.3|1.0|199|1|14|
|530|direct|direct|1000|1|0|0.5|74|126|2|
|534|direct|direct|1000|24|0|0.5|199|1|4|
|551|direct|direct|1000|1|0|0.25|71|129|2|
|552|direct|direct|1000|1|0|1.0|76|124|3|
|562|direct|direct|1000|24|0|0.25|199|1|2|
|563|direct|direct|1000|24|0|1.0|196|4|10|
|744|direct|direct|3000|1|0.3|0.5|26|174|0|
|747|style|band|3000|24|0.3|0.5|199|1|5|
|748|direct|direct|3000|24|0.3|0.5|131|69|5|
|763|style|band|3000|1|0.3|1.0|198|2|7|
|764|direct|direct|3000|1|0.3|0.25|25|175|1|
|765|direct|direct|3000|1|0.3|1.0|21|179|0|
|774|direct|direct|3000|24|0.3|0.25|134|66|2|
|775|direct|direct|3000|24|0.3|1.0|131|69|2|
|848|direct|direct|3000|1|0|0.5|24|176|1|
|851|style|band|3000|24|0|0.5|198|2|10|
|852|direct|direct|3000|24|0|0.5|145|55|6|
|864|variable|band|3000|1|0|0|198|2|5|
|869|direct|direct|3000|1|0|0.25|24|176|0|
|870|direct|direct|3000|1|0|1.0|25|175|0|
|875|variable|band|3000|24|0|0|198|2|2|
|880|direct|direct|3000|24|0|0.25|136|64|6|
|881|direct|direct|3000|24|0|1.0|135|65|9|

The full audit retains all denominators, estimates, other controls and recovery trends. No calibration threshold is released from this failed check.
