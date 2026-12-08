import torch


def row_second_moment(gradients):
    gradients = list(gradients)
    if not gradients:
        raise ValueError("per-example gradients required")
    m, d = gradients[0].shape
    if m < 1 or d < 1:
        raise ValueError("nonempty matrix blocks required")
    C = torch.zeros((m, m), dtype=torch.float64)
    for G in gradients:
        G = G.detach().cpu().double()
        if G.shape != (m, d) or not bool(torch.isfinite(G).all()):
            raise ValueError("invalid sample gradient")
        C.addmm_(G, G.T)
    return C/(len(gradients)*d)
