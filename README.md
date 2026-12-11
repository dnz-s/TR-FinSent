# TR-FinSent: Turkish Financial Sentiment Lexicon

TR-FinSent is a domain-specific lexicon for sentiment analysis of Turkish financial social-media and investor-forum text. Entries (words, multi-word expressions, market jargon, abbreviations, emojis and emoticons) are labelled on two dimensions: **polarity** (positive / negative) and **suspicious** content.

| Category | Entries |
|---|---|
| Positive | 1,523 |
| Negative | 2,395 |
| Suspicious | 233 |
| **Unique entries** | **4,146** |

Category counts exceed the number of unique entries because an entry may be both polar and suspicious.

## Citation

If you use TR-FinSent, please cite:

> Sevinç, D., & Coşkun, M. (2026). The impact of social media and internet forums posts on the stock market dynamics: A sentiment analysis using a lexical approach in Borsa İstanbul. *Applied Economics, 58*(18), 3490–3502. https://doi.org/10.1080/00036846.2025.2486791

A machine-readable citation is provided in `CITATION.cff` (GitHub: *Cite this repository*).

The lexicon is archived on Zenodo: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25092642.svg)](https://doi.org/10.5281/zenodo.25092642) (DOI for all versions; resolves to the latest release).

## Repository contents

```
TR-FinSent/
├── dictionary/
│   ├── TR-FinSent.csv            # lexicon
│   └── TR-FinSent_antonyms.csv   # market-direction antonym pairs
├── trfinsent.py                  # reference scorer
├── example_usage.ipynb           # worked example (synthetic sentences)
├── requirements.txt
└── CITATION.cff · LICENSE
```

The repository contains no social-media posts or forum comments; all examples are synthetic.

## Lexicon construction

The lexicon was developed in the doctoral dissertation *The Effect of Social Media and Internet Forums Contents on the Stock Market* (Anadolu University, 2024) and subsequently extended. Candidate entries were compiled from:

* SentiTurkNet (Dehkharghani et al., 2016, 2017);
* the Loughran and McDonald (2011) financial sentiment word lists;
* Kızılkaya's (2018) corpus of positive and negative expressions;
* Güngör's (2016) study of Borsa İstanbul jargon;
* the financial glossaries of the Central Bank of the Republic of Türkiye and Borsa İstanbul;
* jargon, abbreviations and emojis observed on Twitter (X) and Investing.com.

Entries were labelled manually by two annotators and cross-validated.

## Categories

* **Positive / Negative**: tone towards the market or the stock under discussion. The two categories are mutually exclusive.
* **Suspicious**: discourse associated with manipulation, speculation or steering (e.g., invitations to private Telegram groups, "patron kağıdı", "balina"). The category flags such discourse; it does not establish that manipulation occurred. An entry may be suspicious and polar at the same time (e.g., "gangster": negative and suspicious).

Text-level classification follows two schemes: **ternary** (positive / negative / neutral) and **binary** (suspicious / non-suspicious). A text with no matches, or with equal positive and negative matches, is neutral.

Several abbreviations are included deliberately because of their platform-specific use: "te", "teee" and variants invite users to Telegram groups; "ytd" (*yatırım tavsiyesi değildir*, "not investment advice") accompanies tip-giving posts; "spek", "speek" and "cimer" occur in speculation and complaint contexts.

## File format

`dictionary/TR-FinSent.csv` (UTF-8, one entry per row):

| Column | Definition |
|---|---|
| `Word` | Entry |
| `Lemma` | Zemberek lemma key, e.g. `düşmek`, `başarı\|Without`, `gelmek+NEG` |
| `MatchType` | `lemma`: matches all inflected forms of the key; `surface`: matches the written form only |
| `Type` | `word`, `phrase`, `emoji`, `emoticon` |
| `Polarity` | `1` positive, `-1` negative, `0` none (suspicious-only entries) |
| `Suspicious` | `1` suspicious, `0` otherwise |
| `Seed` | Category for which the entry is a seed word; empty otherwise |
| `Variant_of` | Standard spelling if the entry is a non-standard variant (e.g. `manüpilasyon` → `manipülasyon`); empty otherwise |

* **Seed words** (`Seed`): 72 context-independent entries (26 positive, 24 negative, 22 suspicious), intended as seed sets for corpus-based lexicon expansion (e.g., embedding similarity) in new domains or periods.
* **Spelling variants** (`Variant_of`): 80 non-standard spellings are retained as separate entries, since they occur in user-generated text, and linked to their standard form. The column is documentary and does not affect matching.
* **Antonyms** (`TR-FinSent_antonyms.csv`): 39 market-direction antonym pairs (e.g., tavan–taban, al–sat, boğa–ayı, kâr–zarar, 📈–📉). Members of each pair must have opposite polarity; `trfinsent.antonym_conflicts()` returns violating pairs and should be re-run after any edit to the lexicon.

When opening the CSV in Excel, import it as UTF-8 (*Data → From Text/CSV*).

## Matching procedure

1. Emojis and emoticons are matched before cleaning; repeated emojis are counted separately and the variation selector (U+FE0F) is removed on both sides.
2. URLs, @mentions, #hashtags and $cashtags are removed; numbers are removed together with their case suffix ("3'te" → ∅), which prevents spurious matches of "te".
3. Tokens are analysed with the Zemberek morphological analyser ([zemberek-python](https://github.com/Loodos/zemberek-python)). Citation-form entries match all inflected forms of their lemma ("düşmek" ↔ "düştü", "düşüş"); inflected entries ("bilerek", "olmaz") match their surface form only.
4. Negation and meaning-changing derivational suffixes are part of the key: "düşmedi" does not match "düşmek"; "başarısız" does not match "başarı".
5. Multi-word entries are matched as token sequences (greedy, longest first); tokens inside a matched phrase are not counted again.

Matching behaviour can be changed per entry through the `MatchType` column.

## Scoring

| Method | Tone | Suspicious |
|---|---|---|
| `simple` (default) | P − N | S |
| `ratio` | (P − N) / (P + N) | S / n_tokens |
| `tfidf` | Loughran & McDonald (2011) weighting | same weighting |

P, N and S are the numbers of positive, negative and suspicious matches; unmatched tokens score 0. Period-level scores are obtained by averaging text-level scores. The `simple` formula is the one used in the article cited above.

The scorer in this repository is a revised implementation. The published analyses used exact surface-form matching with an earlier version of the lexicon, which has since been extended; scores produced with this code are therefore not expected to reproduce the published estimates.

`simple` is the default rather than `tfidf` because (i) Turkish agglutinative morphology and the non-standard orthography of social-media text disperse term frequencies across surface forms; (ii) posts are short, so tf ≈ 1 for most matched terms and the TF component carries little information; and (iii) IDF is corpus-dependent and must be re-estimated for each dataset. The `tfidf` option is provided for longer documents or corpus-specific weighting:

$$w_{ij} = \frac{1+\ln tf_{ij}}{1+\ln a_j}\,\ln\frac{N}{df_i}$$

where $tf_{ij}$ is the frequency of entry $i$ in text $j$, $a_j$ the number of tokens in text $j$, $N$ the number of texts and $df_i$ the number of texts containing entry $i$.

## Usage

```python
# pip install -r requirements.txt
from trfinsent import TRFinSent

tf = TRFinSent()
tf.score("Hisse bugün tavan oldu 🚀🚀")
# {'pos': 3, 'neg': 0, 'sus': 0, 'score_simple': 3, 'score_ratio': 1.0, ...}

scores = tf.score_many(df["text"], method="simple")   # pos, neg, sus, n_tokens, score, sus_score
daily = scores.assign(date=df["date"].values).groupby("date")[["score", "sus_score"]].mean()
```

`TRFinSent(context=False)` (default) uses token-level cached analysis (several hundred posts per second); `context=True` applies sentence-level disambiguation at a higher computational cost; `use_lemma=False` disables lemmatization. Without Zemberek, the scorer falls back to surface matching. See `example_usage.ipynb` for a worked example.

## Limitations

* "değil" and "yok" are negative entries; hence "kötü değil" receives a negative score. Verbal negation blocks a match but does not reverse polarity.
* Irony, sarcasm and context-dependent meaning are not captured.
* Slang and abbreviations unknown to Zemberek match their surface form only.
* The lexicon targets user-generated text; results may differ for formal text (e.g., KAP disclosures, annual reports, news).

## License

* Lexicon (`dictionary/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
* Code: MIT.

## References

Dehkharghani, R., Saygin, Y., Yanikoglu, B., & Oflazer, K. (2016). SentiTurkNet: A Turkish polarity lexicon for sentiment analysis. *Language Resources and Evaluation, 50*(3), 667–685. https://doi.org/10.1007/s10579-015-9307-6

Dehkharghani, R., Yanikoglu, B., Saygin, Y., & Oflazer, K. (2017). Sentiment analysis in Turkish at different granularity levels. *Natural Language Engineering, 23*(4), 535–559. https://doi.org/10.1017/S1351324916000309

Güngör, O. C. (2016). İstanbul Menkul Kıymetler Borsası özel dili üzerine. *Journal of Turkish Language and Literature, 2*(3), 129–144. https://doi.org/10.20322/lt.96151

Kızılkaya, Y. M. (2018). *Duygu analizi ve sosyal medya alanında uygulama* [Doctoral dissertation]. Sosyal Bilimler Enstitüsü, Bursa.

Loughran, T., & McDonald, B. (2011). When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks. *Journal of Finance, 66*(1), 35–65. https://doi.org/10.1111/j.1540-6261.2010.01625.x
