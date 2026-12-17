import torch


def pairwise_elo_fit(
    num_models: int, model_a: torch.Tensor, model_b: torch.Tensor,
    outcomes: torch.Tensor, steps: int, learning_rate: int | float,
) -> dict:
    M = len(outcomes)
    device = outcomes.device

    ratings = torch.zeros(num_models, dtype=torch.float64, device=device)

    # --- training loop: full-batch gradient ascent, centered each step ---
    for _ in range(steps):
        if M == 0:
            break
        p = 1 / (1 + 10 ** ((ratings[model_b] - ratings[model_a]) / 400))
        resid = outcomes - p
        g = torch.zeros_like(ratings)
        g.index_add_(0, model_a, resid)      # +residual on the A side
        g.index_add_(0, model_b, -resid)     # -residual on the B side
        ratings = ratings + learning_rate * (torch.log(torch.tensor(10.0)) / 400 / M) * g
        ratings = ratings - ratings.mean()

    # --- fitted probabilities from final ratings (works even if steps == 0) ---
    fitted_probabilities = 1 / (1 + 10 ** ((ratings[model_b] - ratings[model_a]) / 400))

    # --- rankings: model indices best-first, ties -> lower index ---
    rankings = torch.tensor(
        sorted(range(num_models), key=lambda i: (-ratings[i].item(), i)),
        dtype=torch.int64,
    )

    # --- union-find for connected components ---
    parent = list(range(num_models))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]    # path compression
            x = parent[x]
        return x

    for a, b in zip(model_a.tolist(), model_b.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # number components by smallest member index: scanning 0..N-1
    # means the first time we meet a root it gets the next id
    ids, comp = {}, []
    for i in range(num_models):
        r = find(i)
        if r not in ids:
            ids[r] = len(ids)
        comp.append(ids[r])
    component_ids = torch.tensor(comp, dtype=torch.int64)
    connected = len(ids) == 1

    return {
        "ratings": ratings,
        "rankings": rankings,
        "fitted_probabilities": fitted_probabilities,
        "component_ids": component_ids,
        "connected": connected,
    }
