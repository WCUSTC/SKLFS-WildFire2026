from mmengine.hooks import Hook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class ValidateBeforeTrainHook(Hook):
    """Run validation once before training starts."""

    def before_train(self, runner):
        if runner.val_loop is None:
            runner.logger.warning('val_loop is None, skip validation before training.')
            return

        runner.logger.info('Running validation before training...')
        runner.val_loop.run()
        runner.logger.info('Validation before training finished. Start training now.')