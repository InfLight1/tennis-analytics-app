## Approved A.3 website update · 2026-12-20

New match opens directly on the input step, with a companion filming guide and saved reports below. Use upright Newsreader for headings and colour for emphasis. The web theme uses Newsreader, ivory pages (#f9f5eb), lighter cards (#fffdf8), pine (#032d20), emerald (#007348) and pale yellow (#d9ed83). See web_assets/theme.css for web tokens, 18px cards, dashboard and report overrides. Landing styles live in landing.css. Use the daylight racket, court and line-contact photos. Keep the bounce visible beside the copy or below it on narrow screens. The example follows scroll continuously with limited acceleration. Native app views retain the original tokens.

# Advantage AI design: "Court" (frozen 2026-11-02, landing added 2026-11-04)

**Name and tagline:** Advantage AI, "Turn Match Data Into Match Wins". Slogan: "Built by a player, for players" (footer on every page).
**Look:** clean, high-contrast, solid tiles on a plain page (no see-through glass); a sharp court photo across the top of each page; ball-yellow for the main action; scoreboard-style numbers. **The website has one fixed look (the Light column); light and dark are for the iPhone app only (Rudra, Nov 4).**
**Came from (round 2, Nov 2):** dashboard = Summit Widgets layout + Apple readability; report on laptops = Hedging Overview scoreboard strip + point-by-point chart; report on phones = Apple, made more tennis. References in `design/references.md`. Approved static pages: `design/versions/court-v3/` (`index.html` dashboard, `report.html` report, `court.css`, `court.js`; local only). Round 1 (Oct 13, dark green + serif) is in git history.
**Same screens on the iPhone app:** the phone layout is the app layout.

## Where the design lives
- `web_assets/tokens.css`: every colour, font, size and radius (website look; dark values for the app are in the table below). Pages use these tokens only.
- `web_assets/court.css`: shared tiles, buttons, fixes list, ball pips (dashboard and report). `web_assets/site.css`: header, footer, phone tab bar. `web_assets/site.js`: draws those.
- Pages: `app.html` (dashboard, `/app`), `report.html`, `account.html` (sign-in + coach view), `landing.html` (front page, `/`), `calibration_demo.html` (new analysis, `/new`).
- Each page's own `<style>`: layout only.

## Colours
| Token | Light | Dark | Use |
|---|---|---|---|
| `--page` | #EDF0F2 | #0E1113 | page |
| `--tile` | #FFFFFF | #1A1E21 | tiles |
| `--tile-2` | #F4F6F7 | #23282C | inner boxes, chips |
| `--line` | #DCE1E4 | #2E3438 | borders |
| `--ink` / `--ink-2` / `--ink-3` | #0F1A14 / #47534D / #5F6A64 | #EEF2EF / #B3BDB8 / #8F9A95 | text |
| `--ball` | #C6DA2C | same | main action (Record, start), "ahead", won pips, ball dot. Text on it is always #0F1A14 |
| `--ball-soft` | #EFF5C8 | #2A3214 | "Try this" boxes |
| `--lost` / `--lost-soft` | #C2412F / #FBE5E1 | #F2836F / #3A221E | points lost only (the bar's seven parts: `--lost-1` to `--lost-7`) |
| `--night` | #0F1A14 | #000000 | the dark "New match" tile, #1 FIX tag |
| `--line-2` | #C3CBCF | #41494E | stronger borders, input edges |
| `--ball-deep` | #5C7300 | #C6DA2C | ball colour as text on light tiles |
| `--tint-court` / `--tint-good` / `--tint-sand` | #E3F0EA / #EFF4D8 / #F6EFE1 | #16251F / #20270F / #2A241A | coach section tints |

## Type
- **One type system on every website page (Rudra, Nov 4: landing and dashboard must feel like one site):** **Newsreader** titles (regular or 500, italic for key words on the landing page), **Instrument Sans** everywhere else. **iPhone app fonts (Rudra, Nov 4, option C):** Newsreader for big titles, Apple's system font for everything else, so it feels a bit different from the website but still familiar. Never bundle SF Pro.
- Scoreboard numbers: **Barlow Condensed 700** (Google Fonts), numbers only.
- Headings 700 with tight tracking: XL clamp(2.4rem, 5.4vw, 3.6rem), L clamp(1.6rem, 2.6vw, 2.1rem), M 1.3rem, S 1.05rem. Body 1.0625rem.
- Laptops (1100px+): base size 118.75% (body about 20px), page width 1400px, bigger tiles/buttons/pips.

## Shape, spacing, motion
- Radius 20px tiles (24px on laptops), 12px inner boxes, pills for buttons/tabs. Tap targets 44px+ (main button 58px, 66px on laptops).
- Gutter clamp(16px, 4vw, 48px); sections 56px apart (40px on phones); on the dashboard up to 104px apart, tiles 28px apart, with clear space above the footer on every app page (Rudra, Nov 4: it felt cramped).
- Motion level **None**: only tap feedback (press scale .97, 120-200ms colour changes). Nothing moves on scroll. Reduced motion respected.

## Layout rules
- **Dashboard (signed-in home, `/app`):** order is fixed. 1) Court photo + "Hi, name". 2) Two tiles: **This week's fix** (white: one insight, one big number, Try this, Watch the points) and **New match** (dark: Record match in ball-yellow, Upload a video, filming tip). 3) Your latest match: top 3 fixes + what you did well. 4) Recent matches (scoreboard scores, Win/Loss tags). 5) **Your numbers** (data for keen players), always last, latest match first in every chart. Never open with data.
- **Report:** photo header with title, Save as PDF, Share with your coach, Player tabs. Then the **#1 FIX scoreboard strip** (fix, line, ball pips, big count), watch the points (video + moment times + Try this) beside the top fixes, what went well (big numbers + ball pips), serve and return (each with a plain line), point by point (yellow ahead, red behind), how sure the app is.
- **Phone:** one column, same order, solid bottom tab bar (Home, Matches, Record as a ball, Account).
- Charts: plain labels, say "fewer is better" / "more is better", a one-line verdict, latest first; built for players and coaches, not analysts.
- Kept from round 1 (behaviour, restyled): New analysis steps (Upload | Record switch, camera preview, mark the court with the 7 draggable dots, full-screen recording view); Save as PDF print layout; My reports cards with delete (asks first); passcode + sign-in.

## Landing page (`/`, Nov 4)
- One shared header (`site.js`, same logo, links change when signed in) and footer. The logo always opens this page; signed-in players also get an About link. Signed-in visitors see "Go to your dashboard"; the app pages link back here from the footer and the empty dashboard.
- Landing opens on the drawn back-fence court with a moving ball: no light poles, no players (Rudra, Nov 4: tried a dusk photo and reactive players; players hurt the premium feel).
- `court-night-*.webp`: a still of the landing court, now used only on the landing and new analysis pages (Nov 8: app pages use the shot-arc header).
- Colours added: `--court-deep` #0A1410 (page dark), `--court-out` #154734, `--court-in` #1E7A52, `--court-line` #EEF2EF, `--lost-glow` #F2836F.
- **Nov 8 (Rudra: more colour, no more court pictures):** page headers (dashboard, report, account) are the night sky with dotted shot arcs and a glowing ball (`--arcs`, `--sky-deep` #0B1622, `--sky-glow` #16324F), replacing the court photo. Section colours from tennis surfaces, light / dark: `--clay` #C4572D / #F08D63 (fixes, #1 fix tag, points lost by type), `--grass` #2C8549 / #5CC283 (went well, points won), `--hard` #2B66CC / #7AA8F2 (serve, return, how the match went, recent matches, watch). Tiles get a 5px top edge and a soft wash in their colour (`.tone-clay|grass|hard|ball` in `court.css`); their big numbers take the colour. Ball-yellow stays the main action.
- **Wow moment:** a drawn court, seen from the back fence where the phone films, with a rally that ends in the net. Scrolling raises the camera overhead, the 11 lost points of the example match land on the court, then the net errors light up and the #1 fix card appears. Real counts; spots labelled as illustration.
- Order: court story, how it works (3 steps), the report, 17 of 20 band, for coaches (sample team view, labelled), for parents and schools, Every point counts. No price shown yet. Motion is this one moment only; reduced motion or no scripts shows everything stacked.
- Signed-in players go to `/app` (`/?stay=1` keeps them on the page).

## Coach view (`/account`, Nov 4)
- Built around **whole-team drills**, not separate groups (Rudra: coaches run things the whole team does). Order: This week's team practice (most common fix, whole-team drill, who this helps most) beside the team code; Next team drills; Team strengths; No report yet; Players (each row shows the #1 fix and trend, opens for more).
- Mild section tints: `--tint-court` #E3F0EA (next drills), `--tint-good` #EFF4D8 (strengths), `--tint-sand` #F6EFE1 (no report yet).

## The one bold thing
The **#1 fix as a scoreboard** (big condensed count + one ball per lost point) next to a bright ball-yellow Record button. Everything else stays quiet.

## Always / Never
- **Always:** real data only (sample data labelled); solid tiles; ball-yellow only for the main action and "good" (landing: also the 17 of 20 band); red only for points lost; check at 375px and laptop width.
- **Never:** see-through/glossy glass cards; low-contrast text on photos (darken behind text); competitor names; text inside images; AI technique advice; new colours/fonts outside `tokens.css`; generic AI looks (purple gradients, neon on black, walls of identical cards).
