<div align="center">

<img src="web_assets/icon.svg" width="72" alt="Advantage AI logo">

# Advantage AI

**Turn match data into match wins.**

Film a singles tennis match on a phone. Each player gets a report that ranks what cost them the most points, with a tactic, a habit and a drill for each fix, and a coach sees the whole team's weak spots on one page. It's made for junior and high school players and their coaches.

*Built by a player, for players.*

[**See an example report**](https://rudragoel10--tennis-perf-app-web-app.modal.run/example) · [Open the app](https://rudragoel10--tennis-perf-app-web-app.modal.run)

![Python](https://img.shields.io/badge/Python-3.12-2F5D3A?logo=python&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-HTML%20%2B%20CSS-2F5D3A?logo=javascript&logoColor=white)
![YOLOv8](https://img.shields.io/badge/Ball%20model-YOLOv8%20(trained%20by%20me)-2F5D3A)
![Modal](https://img.shields.io/badge/Runs%20on-Modal%20cloud%20GPUs-2F5D3A)

</div>

<p align="center">
  <img src="docs/screenshots/home.jpg" alt="Advantage AI home page: Turn match data into match wins" width="100%">
</p>

## Why I built it

I built Advantage AI after losing a JV match for my high school team, because when it ended, I could not say what had actually gone wrong. My coach had not been at the match and nobody had recorded it, so neither of us could point to a single thing I should practice before the next one.

This problem is not only mine, of course. Not every player has a private coach, and on match day our school coach is watching several courts at once, so no one can see every point. Most players already own a phone, though, and almost every court has a fence to set it on. I wanted Advantage AI to turn that simple setup into a clear list of what to fix, so any player, including my teammates, can walk into practice knowing where their time should go.

## What it does

Using the app takes three steps, and the player only has to do the first two.

1. **Add your match.** Sign in, then upload the video after the match, or use **Record match** to send it from your phone while you play. In **hands-free** mode the phone talks you through aiming it, marks the court and starts recording by itself.
2. **Check the court.** The app finds the court lines by itself and places the dots, so you only have to check them and name both players.
3. **Get the report.** For a 12-minute clip, the analysis takes about five minutes once the video is in.

Each player gets their own report, and it is built to be acted on right away:

- **Your #1 fix**, then the **top 3 things to fix**, ranked by how many points each one cost.
- A **tactic, habit and drill** for every fix, and **video clips of the points it cost**, with the points so far and the ball marked on screen.
- What **went well**, how each point was lost or won, and first and second serve percentages.
- **Share with your coach** or **Save as PDF**, so the report reaches the coach before a lesson.

Players and coaches have accounts. A player's dashboard shows their fixes and trends across matches, and a coach's team page shows the team's common weak spots with a team drill, plus each player's #1 fix.

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/report-top.jpg" alt="Report: the #1 fix, video of the lost points and the top 3 fixes"></td>
    <td width="50%"><img src="docs/screenshots/report-details.jpg" alt="Report: what went well and how the points were lost"></td>
  </tr>
  <tr>
    <td align="center"><sub>The report opens on the player's #1 fix and the points it cost</sub></td>
    <td align="center"><sub>What went well, and where every lost point went</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/coaches.jpg" alt="For coaches: the team's weak spot with a team drill"></td>
    <td width="50%"><img src="docs/screenshots/account.jpg" alt="Accounts: sign in, join a team, play solo or set up a team as a coach"></td>
  </tr>
  <tr>
    <td align="center"><sub>Coaches see the team's weak spots on one page</sub></td>
    <td align="center"><sub>Accounts for players, teams and coaches</sub></td>
  </tr>
</table>

## How it works

```mermaid
flowchart LR
    A[Phone video<br/>from the fence] --> B[Find the court<br/>lines]
    B --> C[Track ball and players<br/>on cloud GPUs]
    C --> D[Hits, bounces,<br/>in or out]
    D --> E[Who won each point<br/>two-serve rules]
    E --> F[Rank what cost<br/>the most points]
    F --> G[Claude writes<br/>tactic, habit, drill]
    G --> H[Report for<br/>each player]
```

- **Ball detection.** From the fence, the ball is only a few pixels wide and often blurs into a streak, so ready-made detection models missed most of it. I trained my own **YOLOv8** model on about 1,400 frames I labeled, which brought its mAP50 for the ball to about 0.76. The version running now looks at three moments of the video at once, so a moving ball stands out from things that stay still. It reads every video at 1080p, because reading the far court in 4K got more points wrong on the singles matches I tested.
- **Ball tracking.** Standard trackers expect objects to move smoothly, so they kept losing a ball that changes direction at every hit and bounce. I built a linker that predicts where the ball should be next from its speed and direction, which also lets it ignore stray balls on the court.
- **Court mapping.** The app finds the court by masking the white paint, detecting straight lines, and testing pairs of lines against a model of a real court. The best guesses are then tried as real cameras in 3D: the height of the net shows whether a line is the baseline or the service line. From that fit, it computes a **homography** (a map from the video picture to a flat, top-down court in meters), so bounces and player positions are measured in real distances.
- **Players.** The ball is often out of sight just when a point ends, but the players give it away: they run, get ready and swing during a point, and turn and walk after it. A general picture model (DINOv2 by Meta) describes how each player looks eight times a second, and two small networks I trained say whether a point is being played and who is hitting. They learned from matches with an on-screen scoreboard, so nobody had to label anything.
- **A second opinion.** Two more small networks (built on YOLOv8) watch and listen to the five seconds around the end of every point, without knowing what the app has decided. They are right less often than the app, but they are wrong about other points. Where both agree, the call counts as surer, and where they don't, the score has more to say. They learned from the same matches, with the scoreboard covered up.
- **Points.** Hits and bounces show up as sudden changes in the speed of the ball. Every call I make without thinking as a player had to become a precise rule, like telling a serve toss apart from the actual serve, calling a ball in or out with a small tolerance, and applying the two-serve rule step by step.
- **Score.** A tennis game limits who can have won each point: the serve only changes hands when somebody has won the game, and the players change ends after odd games. So the app weighs every possible course of the match (a **hidden Markov model** over the scoreboard) against what it saw, corrects single calls that don't fit, and marks the ones that are still shaky for the players to check.
- **Who is who.** Players change ends, so the app compares how the players at both ends look in every rally (the numbers from the picture model above) and notices when the two sides trade places. Light and shade change the looks slowly, a change of ends turns them around at once. Where the looks can't tell, the colours of the clothes and the score decide.
- **Speed.** A 12-minute 4K video is about 1.5 GB, which is far too slow for one machine, so the app splits it into up to 10 pieces that run on cloud GPUs at the same time and merges the results before scoring.
- **Advice.** My code finds the patterns that cost each player the most points and ranks them. Then **Claude Sonnet** (with Claude Haiku as a backup) turns only those patterns into clear, encouraging practice advice in plain words, and it never sees the video.

## Tech stack

| Part | What it uses |
|---|---|
| Website | HTML, CSS and JavaScript (no framework), works on phone and computer |
| iPhone app | Expo (React Native) with its own background uploads, in private testing |
| Server | Python 3.12, FastAPI, hosted on [Modal](https://modal.com) |
| Detection | YOLOv8 (my own ball model, standard model for players), ByteTrack for players, DINOv2 (how the players look), OpenCV |
| Analysis | NumPy and pandas: court mapping, hit and bounce detection, scoring rules |
| Advice | Claude Sonnet, Claude Haiku as backup (Anthropic API), given only the patterns my code found |
| Uploads | Video sent in 16 MB pieces straight to cloud storage, so long videos keep going on weak Wi-Fi |

## Accuracy

To test the app, I labeled one full match by hand, point by point, and compared the calls of the app against my own labels.

- It picked the correct winner for **17 of 20 points (85%)**, and every winner it called was right. For the other 3 it called no winner rather than a wrong one.
- 6 of those 20 were first serves the app had to work out were faults.
- It named the right server for **every point it found**, which matters because the two-serve rule depends on knowing who is serving.
- That is one match on one court. On **six singles matches it was not tuned on**, scored against the on-screen scoreboard, it picked the right winner for **237 of 304 points (78%)**.
- **Doubles is less reliable.** On **ten doubles matches it was not tuned on**, it picked the right winner for **416 of 559 points (74%)**. On another match, tuned on the first half and scored on the second, it got 76 of 91 (84%).
- When the app itself says a call is sure, it was right for 539 of 612 calls (88%) on all of these matches.
- **The strictest test so far (December 30).** Six 50-minute TV matches the app had never seen (three singles, three doubles, counted in the numbers above), with the scoring rules written down before the first run: **223 of 320 winners right (70%)**, singles 114 of 158 and doubles 109 of 162. It found 321 of the 351 points, and 44 of the 373 points it reported in play were not real ones (12%). It found the court by itself in five matches; the sixth was marked by hand. Four of the videos are old TV recordings with stripes on everything that moves, which phones don't have. With the stripes taken out, it got 244 of 320 (76%).
- **How the other matches were scored (December 29).** They stay out of all tuning; I score them again after big changes to the engine and only look at the totals. Four of the doubles matches have a scoreboard made by another app, which is sometimes wrong itself. Three matches are uncut. The others have the time between points cut out, so I put the breaks back (changeovers as long as real ones), and in most of them hold the players still for 2 seconds before each clip. Without that the app joins points together and scores lower. That is a bit kinder than a real recording.

## What I'm improving

- **Testing on more matches.** I want to label matches on different courts, with different players and lighting, so the point calls keep getting more reliable.
- **Sharper calls at the far end.** A single pixel at the far baseline covers 5 to 10 centimeters, so I am working on making in and out calls there as exact as the near side.
- **New courts.** I am labeling reuse-allowed match videos from other courts online, so the ball model learns courts it has never seen.
- **Doubles.** The app now follows all four players and works out points in doubles, but its calls need to get much closer to singles.

While the app is in testing, signing up uses a passcode. The example report is open for anyone to see.

The tips focus on tactics and practice, so the app works alongside a coach and gives every lesson a head start.

## Privacy

Since players are trusting the app with videos of themselves, I feel that protecting those videos matters as much as the analysis itself. Each report opens only for the player, their teammates in it and their coach, and match video can only be watched after signing in as that player or coach. The AI that writes the tips only gets the numbers and never the video. Deleting a report erases its video too, and deleting an account removes the reports only it had. Repeated wrong passwords or codes pause further tries.

## What coaches told me

I showed the app to my coach, Adriana Ciarnuto, who has been teaching tennis for more than 30 years. She told me that coaches do not have time to watch even one of their players' matches fully, and that she thinks the app will help a lot of coaches and students. She and another coach both said that line calls would be one of the most useful features to add, since arguments over in or out calls happen at every level, from juniors to adults.

## What's next

1. **More accurate calls**, by testing on more matches and courts, since every other feature depends on them.
2. **A pilot with my school team** for the spring season, players and coach.
3. **What coaches asked for** that isn't built yet: line calls accurate enough to settle in or out arguments, and serve speed.
4. **A simpler way to film**, so any player or parent can set up a phone in a minute.

## Project layout

```
modal_app.py            Web server, accounts, upload handling and the cloud pipeline (Modal)
landing.html            Home page
calibration_demo.html   New match: upload or record, court marking
report.html             Player report
app.html, account.html  Player dashboard, coach team page, sign-in and sign-up
mobile/                 iPhone app (Expo)
camera_test.html        Checks what a phone camera records in the browser
web_assets/             Shared styles, header and footer, upload and Record match code, images
Code/                   Pipeline modules (court, tracking, events, scoring, profile, advice)
Code/test_*.py          Tests
Code/legacy/            My first pipeline, kept as history (not used by the app)
Training/               Ball-model training and evaluation scripts
design/                 Approved page designs and references (see DESIGN.md)
ground_truth_*.csv      My hand labels for the test match
```

## Running it

The app runs on [Modal](https://modal.com). You need a Modal account, the trained ball model on the Modal volume, and three Modal secrets: `app-passcode`, `anthropic` (Anthropic API key) and `r2` (cloud storage keys).

```bash
pip install modal
python -m modal deploy modal_app.py
```

Each test file runs on its own from the project folder, for example:

```bash
python Code/test_rally_outcomes.py
```

## License

[MIT](LICENSE) © 2026 Rudra Goel
