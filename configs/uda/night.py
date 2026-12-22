source = 'day'
target = 'night'
source_epochs = 4
source_steps_per_epoch = 3093
target_size = 3385
target_per_gpu = 1
things = [1, 2, 4, 6, 7, 8, 10]
adaptation = dict(decay=0.9998, freeze_bn=False, brightness_max=0.2, sensor_radius=1.5)
thing_filter = dict(classes=[7, 8], min_prob=0.4)
