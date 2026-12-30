# Can native UniMate in-betweening produce a seamless loop?

Matching endpoint poses worked. Continuous motion throughout the clip remains an open requirement. Keep Loop experimental and evaluate new providers on the whole cycle. Neither trial below changes the Studio sampler.

## Test setup

We used Scout's fitted 17-joint rig, the local UniMate v3 checkpoint, CPU inference, seed 42 and 60 keys at 30 fps. Each trial first sampled a reference from the prompt. The second pass used [UniMate's in-betweening sampler](https://github.com/Friedrich-M/UniMate#motion-in-betweening) with the same prompt and weights.

- **One pose** pinned reference frame 30 at keys 0 and 59.
- **Five frames** pinned reference frames 26–30 at keys 55–59 and 30–34 at keys 0–4. This supplies motion through the restart.

We removed net horizontal root travel for in-place export. Both trials omitted automatic recovery, smoothing, motion classification and prompt-specific handling. Each BVH includes a shared closing key for interpolation. Play keys 0–58 before repeating.

## Findings

The restart column measures the largest change in a joint's rotation step from the last interval to the first. The peak column measures the same quantity anywhere in the clip. Values are angles in degrees between successive local rotation increments on SO(3), maximized over 17 joints. A high value can be intentional during an attack. A peak where generated frames meet pinned frames is a reason to inspect the transition. These measurements do not assess foot sliding or whether a prompt was followed.

| Prompt | One pose restart | One pose peak | Five frames restart | Five frames peak | Key at peak (five frames) |
|---|---:|---:|---:|---:|---:|
| Run | 84.3° | 84.3° | 3.1° | 31.8° | 16 |
| Backflip | 163.7° | 170.4° | 1.9° | 106.2° | 5 |
| dance with a spin | 137.4° | 137.4° | 2.6° | 43.6° | 4 |
| Sword attack | 137.5° | 137.5° | 2.6° | 42.5° | 34 |

The sword prompt was “A person raises a sword high with their right hand, then swings it down hard in a single powerful diagonal slash.”

All eight clips closed exactly. The five-frame condition reduced the restart discontinuity for every prompt. In the backflip, a joint still moved 98.7° in one frame. The largest change in rotation step occurred at key 5, the first generated key after the pinned passage. The hips did not complete a backward revolution. The spin retained a full turn around the vertical axis, with the largest discontinuity at the last pinned key before the generated passage.

This is a single seed on one skeleton. The results show why endpoint equality alone cannot certify an exported loop. Future comparisons should keep the same inputs and examine the complete motion, foot contact and action fidelity before replacing the current sampler.
