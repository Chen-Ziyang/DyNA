from copy import deepcopy


def copy_model(model):
    ema_model = deepcopy(model)
    for param in ema_model.parameters():
        param.detach_()
    return ema_model


def update_global_average_variables(global_model, model, iters):
    for ga_param, param in zip(global_model.parameters(), model.parameters()):
        ga_param.data[:] = ga_param.data[:] * iters / (iters + 1) + param.data[:] / (iters + 1)
    return global_model


def update_ema_variables(ema_model, model, alpha_teacher, iters):
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data[:] = alpha_teacher * ema_param[:].data[:] + (1. - alpha_teacher) * param[:].data[:]
        # update_param = alpha_teacher * ema_param[:].data[:] + (1. - alpha_teacher) * param[:].data[:]
        # ema_param.data[:] = ema_param.data[:] * iters / (iters + 1) + update_param.data[:] / (iters + 1)
    return ema_model