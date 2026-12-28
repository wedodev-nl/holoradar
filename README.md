# HoloRadar

Version 1.0

Film your Pokémon, Yu-Gi-Oh! and One Piece cards and see the live price on every card.

- `index.html` is the app, `i18n.js` holds the translations, `worker.js` finds and compares cards, `data/` is the index of all cards.
- Pokémon prices: Cardmarket (EUR) and TCGplayer (USD), live from [TCGdex](https://tcgdex.dev).
- Yu-Gi-Oh! and One Piece prices: TCGplayer through [TCGCSV](https://tcgcsv.com) (thank you!), fetched daily by the *Update prices* workflow and converted to euros with the ECB rate.
- Yu-Gi-Oh! card data: [YGOPRODeck](https://ygoprodeck.com).
- Recognition runs in the browser with OpenCV.js and Tesseract.js. Camera images are never uploaded.
- New sets: run the *Build card index* workflow under Actions.

## Languages

The app follows the language of the device and falls back to English. Visitors can switch with the translate button. To add a language, copy one entry in `i18n.js` and translate it.

## Card language and own price

Pick the language of a card in the card panel. There are no free prices per language, so for any language other than English the amount is a guide price. Your own prices are stored on your device only.

## Images on the start page

Replace `card-left.jpg`, `card-center.jpg` and `card-right.jpg` in `images/`. Keep the file names; portrait 630 x 880 fits best.

The game names are images too: `logo-pokemon.webp`, `logo-yugioh.png` and `logo-onepiece.png`. A transparent PNG of 480 x 180 fits best; other sizes are scaled to fit.

## Run locally

    python3 -m http.server 8000

Then open http://localhost:8000. The camera only works on localhost or over https.

## Branches

`main` holds the app. `prices` is created automatically every evening and only holds the latest price list. Without it the app uses the copy in `data/prices.json`.

Fan project, not affiliated with Nintendo, The Pokémon Company, Konami, Bandai or Toei.
