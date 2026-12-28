# Lesson 2: Data Cleaning, Augmentation and Deployment
For this post, I want to clean the dataset and improve the European Flags Classifier with the concepts learned in lesson 2, such as using data augmentation.

In addition, I want to deploy the model this time.


```python
# make sure to get the latest fastai version
%pip install -U fastai
```

Let's look at our model's performance so far in more detail.

In my previous post on lesson 1, I just ran the cell where I used ``fine_tune`` a couple of times and then roughly averaged the accuracy. <br>
Now I want to have a more concrete way of saying whether a model has improved or not.

To do that, I will run the training process a couple of times to get a closer estimate of the models performance. Then I will plot the results and compare the two approaches.


```python
from fastcore.all import *
from fastai.vision.all import *
path = Path("european_countries_old")
```


```python
def get_final_accuracies(dls: DataLoaders, num_rounds: int = 10, num_epochs: int = 5)-> tuple[list, list, Learner]:
	accuracies = []

	learner = None
	for i in range(num_rounds):
		if learner:
			del learner # delete the previous learner
			torch.cuda.empty_cache() # clear the GPU memory

		learner = vision_learner(dls, resnet18, metrics=accuracy) # I will use the same model and metrics as last time, to compare the approaches
		with learner.no_logging(), learner.no_bar():
			learner.fine_tune(num_epochs)

		final_valid_loss, final_accuracy = learner.validate()
		accuracies.append(final_accuracy)
		
	return accuracies, learner # just return the last learner, to not keep all of them in memory.
    
```


```python
def plot_training_results(accuracies: list):
	fig = plt.figure(figsize=(10, 5))

	plt.boxplot(accuracies)
	plt.title("Final Accuracies over Multiple Rounds")
	plt.ylabel("Accuracy")
	plt.xticks([])

	plt.show()
```

Let's train the model again:


```python
# DataBlock we used last time
flags = DataBlock(
    blocks=(ImageBlock, CategoryBlock),
    get_items=get_image_files,
    splitter=RandomSplitter(valid_pct=0.2, seed=42),
    get_y=parent_label,
    item_tfms=[Resize(256, method="squish")]
)
```


```python
dls = flags.dataloaders(path)
accuracies, learner = get_final_accuracies(dls, 5, 5)

accuracies[-1] # look at the last accuracy
```
























    0.9582856893539429




```python
plot_training_results(accuracies)
```


    
![png](/deep-learning-notes.github.io/assets/images/lesson_2/boxplot_1.png)
    


As discussed in my previous post, the model's performance is artificially high, due to data leakage and many duplicate images.

## **Cleaning the Dataset**

Let's look at the images that were the hardest for the model:


```python
interpreter = ClassificationInterpretation.from_learner(learner)
interpreter.plot_top_losses(10, nrows=2)
```










    
![png](/deep-learning-notes.github.io/assets/images/lesson_2/top_losses_1.png)
    


We can already see a major issues in the dataset. There are multiple flags in one image (turkey and cyprus), historic flags (poland) and duplicates (the two norway flags).

I wrote a small script to find duplicates in the dataset using image hashing (dhash + colorhash). 
I then manually looked over the dataset, removing unsuitable images and any duplicates the script missed (such as mirrored versions).

When I looked over the images, I filtered them based on whether a flag expert would still be able to recognize them.

So I'm keeping images with multiple of the same flag, because these are still predictable.



```python
path = Path("european_countries_new")
len(get_image_files(path))
```




    6151



In total, 2,597 images got removed... (29.71% of my dataset)

Now that the dataset is cleaned, we can train our model again. I expect the accuracy to go down quite a bit, because the validation set no longer contains duplicates of training samples.


```python
dls = flags.dataloaders(path)
accuracies_no_aug, learner = get_final_accuracies(dls, 5, 5)
plot_training_results(accuracies_no_aug)
```






















    
![png](/deep-learning-notes.github.io/assets/images/lesson_2/boxplot_2.png)
    


So the accuracy did drop, as the highest whisker of this boxplot is lower than the lowest whisker of the previous one.

While we cannot say for certain whether this drop was purely caused by fixing the data leakage or exposing the model to fewer total images (since 30% of the data was removed), the final accuracy we got should be the real baseline performance now.

## **Dataset Balance**


```python
def plot_image_distribution_per_class():
	count = {country: len(get_image_files(path/country)) for country in dls.vocab}
	count = dict(sorted(count.items(), key=lambda x: x[1], reverse=True))

	plt.figure(figsize=(10, len(count.keys()) * 0.2))
	plt.barh(count.keys(), count.values())

	plt.show()

plot_image_distribution_per_class()

```


    
![png](/deep-learning-notes.github.io/assets/images/lesson_2/image_distribution.png)
    


There does not seem to be a large imbalance between classes. 
So the model will not be strongly biased towards a class.

## **Data Augmentation**

Next let's start by thinking about possible augmentations that could improve the model's accuracy.

I will try a few different augmentations and resize methods and explain why I chose what.

### **Resize Methods**

### Squish


```python
serbia_img = PILImage.create("country_flags/serbia.png")
show_image(serbia_img);
```


    
![png](/deep-learning-notes.github.io/assets/images/lesson_2/serbia.png)
    


``squish`` potentially alters the proportions of the flag as we can see with this Serbia flag. Its coat of arms is squished.

This also prevents the model from learning the different aspect ratios the flags have, taking away an important decision factor.

### Crop


```python
slovenia_img = PILImage.create("country_flags/slovenia.png")
show_image(slovenia_img);
```


    
![png](/deep-learning-notes.github.io/assets/images/lesson_2/slovenia.png)
    


As visible with this Slovenia flag, ``crop`` can cut out important details, like emblems and in some cases the entire flag, if it takes up only a small portion of the frame.

For the same reason, I will also not use ``RandomResizedCrop``.

### Pad


```python
russia_img = PILImage.create("country_flags/russia.png")
show_image(russia_img);
```


    
![png](/deep-learning-notes.github.io/assets/images/lesson_2/russia.png)
    


The black bar added by ``zeros`` could be mistaken as an actual black stripe on the flag and the black padding reduces the resolution of the actual flag.

But the model mistaking the black padding for an actual stripe should only happen rarely. <br>
As it is just one solid color, it should get recognized as unimportant, especially because on images with an actual background, the black padding does not touch the flag itself.

In addition, this method preserves the ratios of the flags where possible.


```python
austria_img = PILImage.create("country_flags/austria.png")
show_image(austria_img);
```


    
![png](/deep-learning-notes.github.io/assets/images/lesson_2/austria.png)
    


``border`` and ``reflection`` distort the image too much and make it harder for the model to separate certain flags, for example it will get very difficult to differentiate between Austria and Latvia, when Austria's red stripes get stretched like above.

So I will settle for ``pad`` with a grey fill as the best option for my specific problem.

### **Data Augmentation**

Now we could just apply ``aug_transforms`` without any parameters, however there are certain augmentations I want to avoid.

After roughly testing what each transformation does and how it affects training, we can rule out some of them and set some constraints:

- We do not want to flip or mirror them, because this can change the meaning of a flag drastically and after testing, I found out this degrades model performance.

- We do not want to rotate them too much for the same reason. Some rotation can help though, to imitate a picture from a weird angle or a flag hanging from a pole.

- ``zoom`` appears to be similar to crop, therefore has the same problem of possibly cutting off important details. So I will use a small value as cutting off important details happens very rarely.

- I found larger ``warp`` values can heavily distort the flag, so I will use the default value, because the flags are still recognizable and I want to simulate a hanging flag or folds that happen due to wind.


```python
flags = flags.new(
    item_tfms=Resize(256, method="pad", pad_mode="zeros"), # I have already settled for this
	batch_tfms=aug_transforms(
        do_flip=False, # no flipping
        flip_vert=False,
        max_zoom=1.05, # 10% (default) does not cut off too much
        max_rotate=10, # 10° (default) won't distort the flag too much, while imitating flags hanging from a pole slightly or photographed from weird angles
        max_warp=0.2, # 20% (default) To simulate flags waving in the wind, without distorting the flags too much
        max_lighting=0.2 # 20% (default) to simulate shade and strong sunlight, but to not tamper with the color differences between flags
    )
)
dls = flags.dataloaders(path)
dls.train.show_batch(max_n=20, nrows=4)
```


    
![png](/deep-learning-notes.github.io/assets/images/lesson_2/show_batch_1.png)
    


The default values were well balanced already so I did not need any drastic changes for my specific problem.


```python
accuracies_aug, learner = get_final_accuracies(dls, 5, 5)
plot_training_results([accuracies_aug, accuracies_no_aug])
```






















    
![png](/deep-learning-notes.github.io/assets/images/lesson_2/boxplot_3.png)
    


The two plots barely overlap at all.

The left one shows the accuracies with augmentation, while the right one shows the accuracies reached without it.

With augmentation, the middle 50% have shifted upward. This difference at just 5 runs is too small though to claim a statistically significant improvement, but suggests augmentation slightly helped.

It also appears to have lowered the variance, since the runs with augmentation spread on  a smaller range (the middle 50% of the augmented runs are closer to one another). <br>
But again, 5 runs are not enough to statistically conclude this.

While I could run ``get_final_accuracies`` for more rounds and run statistical tests, this high-level comparison should suffice for the scope of this blog post.



Let's see what the model considers hardest now.


```python
interpreter = ClassificationInterpretation.from_learner(learner)
interpreter.plot_top_losses(10, nrows=2)
```










    
![png](/deep-learning-notes.github.io/assets/images/lesson_2/top_losses_2.png)
    


The model struggles with small or malformed flags and ones where the coat of arms is hard to spot.

This makes sense, because the entire image is fed to the model, and not just the singular flag.
Because the model does not know where the flag is located in the image, it treats the background as part of the flag too, leading to possible confusion, if the flag or the coat of arms is not big or prominent enough.

A possible solution would be to train an AI to draw a bounding box around what it believes to be the flag and then have this classifier analyze the image.

Also let's make sure the model does not heavily struggle in picking two countries apart, like Netherlands and Luxembourg, due to their very similar flags.


```python
interpreter.plot_confusion_matrix(figsize=(12, 12))
```






    
![png](/deep-learning-notes.github.io/assets/images/lesson_2/confusion_matrix_1.png)
    


As expected, the hardest countries to pick apart are Luxembourg and Netherlands.

## **Using the model**

Regarding the evaluation, during my holiday, I took some pictures of some flags.
They were taken in a situation where you might use the model, if it was running in production.

I just imagined that I would not know the flag and had a flag classifier running, while taking the pictures, to tell me what country it is.


```python
path = Path("european_countries_test")
```

I will use this separate dataset like a sanity check, to make sure it performs well in a real-life situation it should work in, if deployed.


```python
test_images = get_image_files(path)

test_dl = learner.dls.test_dl(test_images, get_y=parent_label, with_labels=True)
test_dl.show_batch(max_n=33, nrows=4) # full test dataset
```


    
![png](/deep-learning-notes.github.io/assets/images/lesson_2/show_batch_2.png)
    



```python
interpreter = ClassificationInterpretation.from_learner(learner, dl=test_dl)
interpreter.plot_confusion_matrix(figsize=(12, 12))
```










    
![png](/deep-learning-notes.github.io/assets/images/lesson_2/confusion_matrix_2.png)
    



```python
probs, targets = learner.get_preds(dl=test_dl)
(probs.argmax(dim=1) == targets).float().mean() # calculate the accuracy of the test dataset
```








    tensor(0.4242)



Oh that's not great. The accuracy is only 42%, when on the validation set it was about 94%.

This drop in accuracy when tested on production data could be an example of domain shift.
Because while the training and validation images were sharp, had good lighting and the flags mostly took up a bigger portion of the image, here, it's a zoomed-in phone-camera image with poorer quality.

But its important to keep in mind that these were just 33 images taken with bad weather in the same spot. With more data, it's performance might vary from this result.

## **Deployment**

As this experiment shows, the high validation accuracy during training can be misleading regarding real world performance, if the training data differs from the data, the model will be exposed to in deployment.

If I were to seriously deploy such a model, having it analyze just a single image would be too brittle. It would be better to feed each $n$'th frame to the model and then average the predictions.

In my case, running a lightweight model on the phone itself if possible would be the preferred way, because sending many images a second to a server, especially from many phones at once, can be very slow. 
Also if the model would run locally, the recognition would not require internet.


```python
learner.export("european_flags_classifier.pkl") # export the model for deployment
```

Now the model is ready to be deployed.
Despite it struggling with real-world images, it does somewhat work when zooming in and centering the flag, so the model does not get distracted by the background.

For now, I published it using Streamlit here: [european-flag-classifier](https://european-flags-classifier.streamlit.app)
