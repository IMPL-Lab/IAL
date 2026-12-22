source = 'sunny'
target = 'rain'
source_epochs = 4
source_steps_per_epoch = 2818
target_size = 5582
target_per_gpu = 1
things = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
adaptation = dict(decay=0.9996, freeze_bn=True, brightness_max=0.2)
