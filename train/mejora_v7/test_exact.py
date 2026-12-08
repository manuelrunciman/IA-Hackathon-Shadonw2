"""Global weighted RMSE: direct autograd, two-pass derivative and finite difference."""
import torch


def check(weights):
    torch.manual_seed(113)
    x = torch.randn(5, 2, 3, 4, dtype=torch.float64)
    y = torch.randn_like(x)
    d = torch.tensor([1.7, 2.3, 3.1, 4.4], dtype=torch.float64)
    w = torch.tensor(weights, dtype=torch.float64)
    total = w.sum() * 2 * 3
    theta = torch.tensor([.5, -1.1, .3, .9], dtype=torch.float64, requires_grad=True)

    def errors(a, b, t):
        prediction = x[a:b] * t
        prediction = torch.cat((prediction[..., :1].clamp(0, .8), prediction[..., 1:]), dim=-1)
        return prediction - y[a:b]

    def objective(t):
        sse = (errors(0, 5, t).square() * w[:, None, None, None]).sum((0, 1, 2))
        return (torch.sqrt(sse / total) / d).mean()

    direct = objective(theta)
    exact_grad = torch.autograd.grad(direct, theta)[0]
    with torch.no_grad():
        sse = sum((errors(a, b, theta).square() * w[a:b, None, None, None]).sum((0, 1, 2))
                  for a, b in ((0, 2), (2, 5)))
        coeff = 1 / (8 * d * torch.sqrt(total * sse))
        assert torch.allclose(direct, (torch.sqrt(sse / total) / d).mean(), atol=1e-14)
    chunks = [(errors(a, b, theta).square() * w[a:b, None, None, None]).sum((0, 1, 2))
              for a, b in ((0, 2), (2, 5))]
    two_pass = torch.autograd.grad(sum((s * coeff).sum() for s in chunks), theta)[0]
    assert torch.allclose(two_pass, exact_grad, atol=1e-12, rtol=1e-12), (two_pass, exact_grad)
    eps = 1e-5
    for i in range(4):
        delta = torch.zeros_like(theta)
        delta[i] = eps
        fd = (objective(theta + delta) - objective(theta - delta)) / (2 * eps)
        assert torch.allclose(fd, two_pass[i], atol=1e-10, rtol=1e-8), (i, fd, two_pass[i])
    wrong = 1 / (8 * d * torch.sqrt(sse / total) * torch.sqrt(total * sse))
    assert not torch.allclose(wrong, coeff, rtol=1e-4)


if __name__ == '__main__':
    check([1, 1, 1, 1, 1])
    check([1, 2, 1, 2, 2])
    print('autograd and finite difference agree: uniform and weighted global RMSE')
