import torch


def _as_matrix(parameter):
    if parameter.ndim < 2:
        raise ValueError("Stiefel parameters must have at least two dimensions")
    matrix = parameter.reshape(parameter.shape[0], -1)
    if matrix.shape[0] < matrix.shape[1]:
        raise ValueError("Stiefel parameters require rows >= columns")
    return matrix


@torch.no_grad()
def orthogonality_error(parameter):
    matrix = _as_matrix(parameter)
    identity = torch.eye(matrix.shape[1], dtype=matrix.dtype, device=matrix.device)
    return torch.linalg.matrix_norm(matrix.transpose(0, 1) @ matrix - identity) / matrix.shape[1]


class RiemannianSGD(torch.optim.Optimizer):
    """SGD on Stiefel manifolds using tangent projection and QR retraction."""

    def __init__(self, params, lr=1e-3):
        if lr <= 0:
            raise ValueError("lr must be positive")
        super().__init__(params, {"lr": float(lr)})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            learning_rate = group["lr"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                matrix = _as_matrix(parameter)
                euclidean_gradient = _as_matrix(parameter.grad)
                if not torch.isfinite(euclidean_gradient).all():
                    raise FloatingPointError("Non-finite Stiefel gradient")

                # Projection onto T_Theta St: G - Theta sym(Theta^T G).
                theta_t_gradient = matrix.transpose(0, 1) @ euclidean_gradient
                symmetric = 0.5 * (
                    theta_t_gradient + theta_t_gradient.transpose(0, 1)
                )
                tangent_gradient = euclidean_gradient - matrix @ symmetric
                candidate = matrix - learning_rate * tangent_gradient

                # Thin QR is a stable retraction back to Theta^T Theta = I.
                retracted, upper = torch.linalg.qr(candidate, mode="reduced")
                diagonal = torch.diagonal(upper)
                signs = torch.where(diagonal < 0, -torch.ones_like(diagonal), torch.ones_like(diagonal))
                retracted = retracted * signs.unsqueeze(0)
                if not torch.isfinite(retracted).all():
                    raise FloatingPointError("Non-finite Stiefel retraction")
                parameter.copy_(retracted.reshape_as(parameter))
        return loss
