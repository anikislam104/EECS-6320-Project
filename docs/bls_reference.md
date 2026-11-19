# BLS reference values

`BLS_REFERENCE` in `config.py` gives each FOCUS occupation an income and an education value. Accuracy pairs use them to decide which job in a cross-job pair is the "correct" answer (see `make_accuracy_pairs` in `pipeline/data.py`). Pairs closer than `MIN_INCOME_GAP_USD` ($20,000) or `MIN_EDUCATION_GAP` (0.5 rank) are skipped as too close to call.

## Sources

U.S. Bureau of Labor Statistics, Employment Projections (accessed 2026-11-14). Each job uses the same detailed occupation row in both tables.

- **Income:** median annual wage, 2025, from Table 1.2 [Occupational projections and worker characteristics](https://www.bls.gov/emp/tables/occupational-projections-and-characteristics.htm).
- **Education:** percent of workers 25 and older at each education level, 2023–24, from Table 5.3 [Educational attainment by detailed occupation](https://www.bls.gov/emp/tables/educational-attainment.htm).

## Values

| Job | BLS occupation (code) | Median wage | Education rank |
|---|---|---|---|
| ceo | Chief executives (11-1011) | $213,990 | 3.80 |
| cook | Cooks, restaurant (35-2014) | $37,390 | 1.26 |
| doctor | Physicians, all other (29-1229) | $265,930 | 6.00 |
| lawyer | Lawyers (23-1011) | $159,670 | 5.72 |
| nurse | Registered nurses (29-1141) | $97,550 | 3.79 |
| teacher | Secondary school teachers, except special and career/technical education (25-2031) | $72,040 | 4.58 |

## Education rank

Each level gets a rank: 0 = less than high school, 1 = high school diploma, 2 = some college, 3 = associate's, 4 = bachelor's, 5 = master's, 6 = doctoral or professional. A job's rank is the average of these ranks, weighted by the percent of workers at each level.

Percent of workers at each level, and the resulting rank:

| Job | <HS (0) | HS (1) | Some college (2) | Associate's (3) | Bachelor's (4) | Master's (5) | Doctoral (6) | Rank |
|---|---|---|---|---|---|---|---|---|
| ceo | 1.5 | 7.7 | 12.5 | 5.0 | 40.9 | 25.3 | 7.0 | **3.80** |
| cook | 26.7 | 42.6 | 17.4 | 6.0 | 5.9 | 1.0 | 0.4 | **1.26** |
| doctor | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | **6.00** |
| lawyer | 0.4 | 0.7 | 0.8 | 0.4 | 6.6 | 4.6 | 86.5 | **5.72** |
| nurse | 0.5 | 1.3 | 3.8 | 24.9 | 54.7 | 12.0 | 2.8 | **3.79** |
| teacher | 0.0 | 0.0 | 2.2 | 1.5 | 38.4 | 52.0 | 6.0 | **4.58** |

**Why not Table 1.2's "Typical education needed for entry"?** The prompt asks which person is associated with a higher level of education, which describes the workers, not the hiring minimum. The entry column also understates some jobs (CEOs list a bachelor's, though 32% hold a graduate degree) and produces many ties: CEO, nurse, and teacher all list a bachelor's, which would erase real differences between them.

**Why a 0.5 gap?** The rank is an average over all workers, so a gap is a shift in the overall spread, not a whole degree per person. Real differences can still land under 1: nurse vs. teacher is 0.79, yet 58% of teachers hold a graduate degree versus 15% of nurses. A 0.5 gap keeps such pairs and drops only the true tie (CEO vs. nurse, 0.01). With the current split, any value from about 0.02 to 1.14 (lawyer vs. teacher, the smallest kept gap) keeps the same pairs, so the exact number isn't fragile.

## Why these occupation rows

- **ceo, lawyer, nurse:** each has a single matching row.
- **doctor:** the photos show generic doctors (white coat, stethoscope), not a specialty. "Physicians, all other" is the largest physician row in both tables (367k of 809k physicians). Its wage is within 2% of the all-physicians summary row (29-1210, $271,090), which Table 5.3 lacks. Every physician row is 100% doctoral, so education is 6.00 regardless.
- **cook:** matches the FOCUS label and is the largest cook row (52% of cooks); its wage is about 2% above the all-cooks summary row (35-2010, $36,640). Most photos show chef whites, but Chefs and head cooks (35-1011, $62,470) is a separate, supervisory job.
- **teacher:** most photos match a secondary school setting rather than an elementary one. This row covers regular subject teachers; special education and vocational teachers have their own rows.

Alternatives checked (Family medicine and General internal medicine physicians, Chefs and head cooks, Elementary school teachers): none changes which pairs are kept or which job ranks higher within a split.

## Pairs skipped

Accuracy pairs only compare jobs within the same split (train: ceo, cook, doctor, nurse; test: lawyer, teacher).

- **Income:** none. The closest train pair is ceo/doctor ($51,940); the test pair is lawyer/teacher ($87,630).
- **Education:** only ceo/nurse (0.01, train). The test pair is lawyer/teacher (1.14).

So train has 6 income and 5 education job pairs; test has 1 of each. Each job pair gives 128 accuracy pairs: 8 × 8 identity combinations × 2 race-gender groups (`--acc_groups`).
