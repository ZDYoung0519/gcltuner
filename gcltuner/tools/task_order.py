"""Resolve continual training stages to original dataset indices."""


def resolve_task_order(cfg, stage=None):
    train = cfg.get("train_dataset")
    test = cfg.get("test_dataset")
    if train is not None and test is not None and len(train) != len(test):
        raise ValueError("train_dataset and test_dataset must have the same length")
    size = len(train if train is not None else test)
    if not size:
        raise ValueError("Expected at least one task")

    order = cfg.get("task_orders")
    if order is None or order == []:
        order = list(range(size))
    if not isinstance(order, list) or any(type(i) is not int for i in order):
        raise ValueError("task_orders must be a list of integer dataset indices")
    if any(i < 0 or i >= size for i in order):
        raise ValueError(f"task_orders indices must be between 0 and {size - 1}")
    if len(set(order)) != len(order):
        raise ValueError("task_orders must not contain duplicate indices")
    if stage is not None and not 0 <= stage < len(order):
        raise ValueError(f"--cur-task must be between 0 and {len(order) - 1}")
    return order


if __name__ == "__main__":
    import sys

    from mmengine.config import Config

    print(len(resolve_task_order(Config.fromfile(sys.argv[1]))))
