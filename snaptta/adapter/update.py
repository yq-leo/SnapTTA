def sam_first_update(optimizer, loss, state=None):
    if loss is not None:
        optimizer.first_step(zero_grad=True)


def sam_second_update(optimizer, loss, state=None):
    if loss is None or not optimizer.perturbed:
        optimizer.cancel_step()
    else:
        optimizer.second_step(zero_grad=True)
