# Music Recommendation: Comparison of Three Methods

This project compares popularity, user-based collaborative filtering, and content-based recommendation on **synthetic**, randomly generated data. It does not use real users or songs.

## Run

Requires Python 3.9+ and NumPy. From the project folder:

```bash
python -m pip install -r requirements.txt
python experiment.py
```

The script creates or overwrites the files under `results/`. No download of data is required: `experiment.py` generates all input data using fixed seeds. Computed recall is repeatable for the same Python/NumPy implementation; timing varies with hardware, system load and libraries. If `python` is unavailable, try `python3`.

## Experiment

- 300 simulated songs, each represented by one genre (5 categories), mood (3), and tempo (3).
- 50, 100, and 200 users; five seeds (11, 22, 33, 44, 55); two scenarios: `tag` (preferences based on tags) and `mixed` (tag preferences plus latent factors). Ratings add random noise and are rounded/clipped to 1–5.
- Each user rates 30 different uniformly sampled songs; the first 24 are training data, the remaining 6 test data. A rating of 4 or 5 is positive. No test rating is used by any model. Recommendations exclude songs rated in training, but test songs remain candidates.
- Popularity counts positive training ratings; ties are resolved by ascending song ID. Collaborative filtering uses cosine similarity between binary positive-rating vectors, up to 10 positive-similarity neighbors, and sums their similarity-weighted likes. If fewer than five positive-score candidate songs exist, it fills the list with popularity recommendations. Content recommendation uses the sum of tags of positively rated training songs (equivalent in cosine similarity to the mean) and ranks unseen songs by cosine similarity; when the profile is empty, it falls back to popularity. Similarity score ties use ascending song ID.
- Recall@5 is the number of recommended test-positive songs divided by the number of test-positive songs; the average excludes users with no test-positive songs. `eligible_users` reports the number included. Results are averaged over users and then over five seeds, giving equal weight to each seed.
- Preparation is timed once per run. Recommendation timing includes candidate sorting/fallback, excludes preparation and evaluation, uses one warm-up followed by 20 measurements, and is the median total time divided by the number of users. `summary.csv` reports the mean across seed medians. Fallback fraction is the fraction of users whose recommendation required fallback (popularity's value is always zero).

## Output

- `results/results_by_seed.csv`: each experiment, method and seed.
- `results/summary.csv`: mean of the five seeds for each scenario, user count and method.
- `results/example_recommendations.csv`: sample recommendations for user 0, 50 users, seed 11. Song and user IDs start at 0.
- `results/environment.txt`: actual execution environment.

The recommended lists contain songs from the full unrated candidate pool. Since only 6 songs per user are held out, measured recall can be small; unrated songs are not assumed to be dislikes. This is an offline experiment on synthetic data, so findings cannot be generalized to real music services without real-world validation. Timing depends on implementation and hardware.

AI usage: ChatGPT assisted with the project plan, design, code generation and documentation. The actual experiment is run by executing the included program; disclose this assistance accurately in the final report and review the code and results before submission.
