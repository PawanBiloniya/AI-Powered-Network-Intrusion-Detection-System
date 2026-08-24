# Phase 5 Design System Notes

Subject: SOC (Security Operations Center) analyst dashboard for an IDS.
Audience: MCA evaluators + a security analyst persona. Job: scan traffic
health at a glance, drill into model performance, act on predictions.

## Palette (dark, default)
- --bg: #0A0E1A        (deep space navy -- base canvas)
- --surface: #121826    (card/panel surface)
- --surface-2: #1A2333  (hover/elevated surface, inputs)
- --border: #232C3F
- --text: #E7ECF3
- --text-muted: #8B96AB
- --accent: #22D3EE     (cyan -- primary, "network signal")
- --accent-2: #38BDF8   (lighter blue, hover states)
- --danger: #FB7185     (rose -- attacks/critical)
- --success: #34D399    (emerald -- normal traffic/healthy)
- --warning: #FBBF24    (amber -- medium severity)

## Palette (light toggle)
- --bg: #F3F5F9, --surface: #FFFFFF, --surface-2: #EEF1F6
- --border: #E1E6EF, --text: #16202E, --text-muted: #5B6779
- accents unchanged (cyan/rose/emerald/amber keep brand identity)

## Type
- Display/headings: Space Grotesk (technical, distinct, not Inter-everywhere)
- Body/UI: Inter
- Data/metrics/mono: JetBrains Mono -- used for numbers, timestamps, IDs,
  confidence %, model keys. Reinforces "this is a technical instrument."

## Layout
Fixed left sidebar (nav grouped: Overview / Data / Operations / Admin) +
top bar (page title, live status pulse, theme toggle, user menu) + main
content grid. Collapses to offcanvas + bottom-safe hamburger on mobile.

## Signature element
A live "status pulse" dot in the top bar (CSS animated glow, cyan when
a best model is deployed, amber mid-training, rose on failure) --
reused as the visual anchor for "is the system watching traffic right
now." Attack-class color coding is fixed and consistent everywhere
(badges, chart segments, table rows) so the same color always means
the same class across the whole app -- that consistency is the second
signature: color as a legend, not decoration.

## Self-critique
Rejected: neon-green-on-black "hacker matrix" cliche (too on-the-nose).
Rejected: generic Bootstrap default blue/white admin template look.
Kept restrained: one accent hue family (cyan) does most of the work;
rose/amber/emerald reserved specifically for severity semantics, not
decoration.
