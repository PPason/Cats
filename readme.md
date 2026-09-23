# General info

Hierarchic classifier of cats and dogs breed. Firstly, it classifies race (cat or dog)
and then breed of cat or dog.

<div align="center">

<table style="margin-left: auto; margin-right: auto;">
  <tr>
    <th>Cat breeds</th>
    <th>Dog breeds</th>
  </tr>
  <tr>
    <td>
      <ul>
        <li>Persian</li>
        <li>Birman</li>
        <li>Bombay</li>
        <li>Maine Coon</li>
        <li>Ragdoll</li>
        <li>British Shorthair</li>
        <li>Siamese</li>
        <li>Russian Blue</li>
        <li>Bengal</li>
        <li>Egyptian Mau</li>
        <li>Abyssinian</li>
        <li>Sphynx</li>
      </ul>
    </td>
    <td>
      <ul>
        <li>Beagle</li>
        <li>Basset Hound</li>
        <li>Saint Bernard</li>
        <li>German Shorthaired</li>
        <li>English Cocker Spaniel</li>
        <li>English Setter</li>
        <li>Staffordshire Bullterrier</li>
        <li>Shiba Inu</li>
        <li>Yorkshire Terrier</li>
        <li>Keeshond</li>
        <li>American Pitbull Terrier</li>
        <li>Great Pyrenees</li>
        <li>Newfoundland</li>
        <li>Wheaten Terrier</li>
        <li>Japanese Chin</li>
        <li>Scottish Terrier</li>
        <li>American Bulldog</li>
        <li>Havanese</li>
        <li>Leonberger</li>
        <li>Samoyed</li>
        <li>Miniature Pinscher</li>
        <li>Boxer</li>
        <li>Pug</li>
        <li>Pomeranian</li>
        <li>Chihuahua</li>
      </ul>
    </td>
  </tr>
</table>

</div>

# Usage

- Images has to have 3 channels.
- Download parameters from https://drive.google.com/file/d/1BLsr6GFk-jUTRzxcgdPau16sp0p5dyzU/view?usp=sharing

## Results in terminal

Results will be displayed in terminal.

```
py predict.py [image path]
```

## Results in JSON file

Results will be displayed in JSON file (/results_json/[image_name].json)

```
py predict_json.py [image path]
```

# Scheme

Data was split into 3 datasets. First one with dog and cat breeds[1] was split into
two and used to train cat breed and dog breed classifiers. In order to 
distinguish between dog and cat race, 3 more datasets were used [2, 3, 4].
Those 4 created 1 big dataset with cats and dogs. In total, there was 6953 images
of cats and 10351 images of dogs.

<p align="center">
  <img src="readme_images/scheme.png" />
</p>

Each of blocks in image above are separate classifies. Every classifier
is build from 3 different models:

- ResNet101
- DenseNet121
- MaxVit

Already trained on ImageNet. They were adjusted to recognize cats, dogs
and their breeds by retraining their last layer only.

$$
\hat{y} = softmax( \sum_i^N \epsilon_i * model_i(X) )
$$

where $\epsilon_i$ scaling factor for each model (model's weight in voting).

# Examples

## Cats

We have 4 outstanding cats:

- Lucy
- Mokka
- Sherman
- Choco

All of them are known to be "catus domus pospolitus".

<table>
  <tr>
    <td>Lucy</td>
    <td>Mokka</td>
    <td>Sherman</td>
  </tr>

  <tr>
    <td><img src="readme_images/lucy.jpeg" alt="1" width = 1700px height = 600px/></td>
    <td><img src="readme_images/mokka.jpg" alt="2" width = 1700px height = 600px/></td>
    <td><img src="readme_images/sherman.jpg" alt="3" width = 1700px height = 600px/></td>
  </tr>

  <tr>
    <td>Cat 99.986%</td>
    <td>Cat 99.990%</td>
    <td>Cat 99.981%</td>
  </tr>

  <tr>
    <td>
        <ul>
            <li>Persian: 28.468%</li>
            <li>Birman: 22.761%</li>
            <li>Bombay: 21.091%</li>
            <li>Maine Coon: 11.681%</li>
            <li>Ragdoll: 10.638%</li>
            <li>British Shorthair: 2.662%</li>
            <li>Siamese: 1.135%</li>
            <li>Russian Blue: 0.570%</li>
            <li>Bengal: 0.286%</li>
            <li>Egyptian Mau: 0.282%</li>
            <li>Abyssinian: 0.247%</li>
            <li>Sphynx: 0.179%</li>
        </ul>
    </td>
    <td>
        <ul>
            <li>Siamese: 78.320%</li>
            <li>Birman: 15.208%</li>
            <li>Ragdoll: 4.232%</li>
            <li>Russian Blue: 0.591%</li>
            <li>Abyssinian: 0.380%</li>
            <li>British Shorthair: 0.306%</li>
            <li>Bombay: 0.284%</li>
            <li>Maine Coon: 0.187%</li>
            <li>Egyptian Mau: 0.181%</li>
            <li>Bengal: 0.121%</li>
            <li>Sphynx: 0.103%</li>
            <li>Persian: 0.087%</li>
        </ul>
    </td>
    <td>
        <ul>
            <li>Maine Coon: 53.836%</li>
            <li>Persian: 9.462%</li>
            <li>Bengal: 9.170%</li>
            <li>Bombay: 4.590%</li>
            <li>British Shorthair: 4.447%</li>
            <li>Egyptian Mau: 4.126%</li>
            <li>Abyssinian: 3.473%</li>
            <li>Russian Blue: 3.037%</li>
            <li>Ragdoll: 2.733%</li>
            <li>Siamese: 1.847%</li>
            <li>Birman: 1.730%</li>
            <li>Sphynx: 1.547%</li>
        </ul>
    </td>
  </tr>

  <tr>
    <td>Choco</td>
    <td>Sphynx</td>
    <td>Russian Blue</td>
  </tr>
  
  <tr>
    <td><img src="readme_images/choco.jpg" alt="1" width = 1700px height = 600px/></td>
    <td><img src="readme_images/sphynx.jpg" alt="1" width = 1700px height = 600px/></td>
    <td><img src="readme_images/russian_blue.jpg" alt="1" width = 1700px height = 600px/></td>
  </tr>

  <tr>
    <td>Cat 99.993%</td>
    <td>Cat: 99.754%</td>
    <td>Cat: 99.999%</td>
  </tr>

  <tr>
    <td>
        <ul>
            <li>Bombay: 60.371%</li>
            <li>Russian Blue: 10.654%</li>
            <li>British Shorthair: 10.300%</li>
            <li>Sphynx: 7.554%</li>
            <li>Ragdoll: 2.140%</li>
            <li>Maine Coon: 1.651%</li>
            <li>Siamese: 1.611%</li>
            <li>Bengal: 1.592%</li>
            <li>Abyssinian: 1.458%</li>
            <li>Egyptian Mau: 1.375%</li>
            <li>Persian: 0.963%</li>
            <li>Birman: 0.332%</li>
        </ul>
    </td>
    <td>
        <ul>
            <li>Sphynx: 91.560%</li>
            <li>Abyssinian: 3.973%</li>
            <li>Russian Blue: 0.983%</li>
            <li>Bengal: 0.909%</li>
            <li>Egyptian Mau: 0.771%</li>
            <li>Bombay: 0.661%</li>
            <li>Siamese: 0.435%</li>
            <li>British Shorthair: 0.302%</li>
            <li>Maine Coon: 0.155%</li>
            <li>Ragdoll: 0.148%</li>
            <li>Persian: 0.071%</li>
            <li>Birman: 0.031%</li>
        </ul>
    </td>
    <td>
        <ul>
            <li>Russian Blue: 56.207%</li>
            <li>British Shorthair: 35.167%</li>
            <li>Bombay: 1.826%</li>
            <li>Abyssinian: 1.762%</li>
            <li>Egyptian Mau: 1.757%</li>
            <li>Sphynx: 0.831%</li>
            <li>Siamese: 0.735%</li>
            <li>Bengal: 0.663%</li>
            <li>Maine Coon: 0.525%</li>
            <li>Ragdoll: 0.353%</li>
            <li>Birman: 0.087%</li>
            <li>Persian: 0.087%</li>
        </ul>
    </td>
  </tr>
</table>

## Dogs

<table>
    <tr>
        <td>Beagle</td>
        <td>Samoyed</td>
        <td>Pomeranian</td>
    </tr>
    <tr>
        <td><img src="readme_images/beagle.jpg" alt="1" width = 1700px height = 600px/></td>
        <td><img src="readme_images/samoyed.jpg" alt="1" width = 1700px height = 600px/></td>
        <td><img src="readme_images/pomeranian.jpg" alt="1" width = 1700px height = 600px/></td>
    </tr>
    <tr>
        <td>Dog: 98.929%</td>
        <td>Dog: 99.739%</td>
        <td>Dog: 99.489%</td>
    </tr>
    <tr>
        <td>
            <ul>
                <li>Beagle: 81.834%</li>
                <li>Basset Hound: 16.473%</li>
                <li>Saint Bernard: 0.263%</li>
                <li>English Cocker Spaniel: 0.168%</li>
                <li>Shiba Inu: 0.141%</li>
                <li>Chihuahua: 0.124%</li>
                <li>American Pitbull terrier: 0.103%</li>
                <li>German Shorthaired: 0.099%</li>
                <li>English Setter: 0.095%</li>
                <li>Japanese Chin: 0.073%</li>
                <li>Staffordshire Bullterrier: 0.070%</li>
                <li>Miniature Pinscher: 0.068%</li>
                <li>Yorkshire Terrier: 0.061%</li>
                <li>Boxer: 0.053%</li>
                <li>Pomeranian: 0.047%</li>
                <li>Wheaten Terrier: 0.041%</li>
                <li>Newfoundland: 0.041%</li>
                <li>Great Pyrenees: 0.040%</li>
                <li>Pug: 0.038%</li>
                <li>Scottish Terrier: 0.037%</li>
                <li>American Bulldog: 0.034%v
                <li>Leonberger: 0.030%</li>
                <li>Samoyed: 0.024%</li>
                <li>Keeshond: 0.020%</li>
                <li>Havanese: 0.020%</li>
            </ul>
        </td>
        <td>
            <ul>
                <li>Samoyed: 98.750%</li>
                <li>Pomeranian: 0.469%</li>
                <li>Great Pyrenees: 0.123%</li>
                <li>Shiba Inu: 0.111%</li>
                <li>Keeshond: 0.084%</li>
                <li>Japanese Chin: 0.072%</li>
                <li>Scottish Terrier: 0.055%</li>
                <li>Havanese: 0.040%</li>
                <li>Yorkshire Terrier: 0.034%</li>
                <li>Saint Bernard: 0.027%</li>
                <li>Boxer: 0.024%</li>
                <li>Beagle: 0.022%</li>
                <li>Staffordshire Bullterrier: 0.021%</li>
                <li>Wheaten Terrier: 0.021%</li>
                <li>Pug: 0.019%</li>
                <li>Leonberger: 0.017%</li>
                <li>English Setter: 0.017%</li>
                <li>Chihuahua: 0.015%</li>
                <li>English Cocker Spaniel: 0.014%</li>
                <li>American Pitbull terrier: 0.014%</li>
                <li>American Bulldog: 0.013%</li>
                <li>Newfoundland: 0.012%</li>
                <li>Miniature Pinscher: 0.011%</li>
                <li>German Shorthaired: 0.010%</li>
                <li>Basset Hound: 0.007%</li>
            </ul>
        </td>
        <td>
            <ul>
                <li>Pomeranian: 97.113%</li>
                <li>Keeshond: 0.787%</li>
                <li>Samoyed: 0.299%</li>
                <li>Japanese Chin: 0.290%</li>
                <li>Havanese: 0.148%</li>
                <li>Chihuahua: 0.135%</li>
                <li>Shiba Inu: 0.121%</li>
                <li>Yorkshire Terrier: 0.119%</li>
                <li>English Cocker Spaniel: 0.099%</li>
                <li>Beagle: 0.093%</li>
                <li>Leonberger: 0.090%</li>
                <li>Scottish Terrier: 0.081%</li>
                <li>Boxer: 0.074%</li>
                <li>Newfoundland: 0.072%</li>
                <li>Great Pyrenees: 0.064%</li>
                <li>Miniature Pinscher: 0.057%</li>
                <li>German Shorthaired: 0.053%</li>
                <li>Basset Hound: 0.053%</li>
                <li>Staffordshire Bullterrier: 0.048%</li>
                <li>American Pitbull terrier: 0.036%</li>
                <li>Pug: 0.035%</li>
                <li>Saint Bernard: 0.035%</li>
                <li>Wheaten Terrier: 0.034%</li>
                <li>English Setter: 0.033%</li>
                <li>American Bulldog: 0.030%</li>
            </ul>
        </td>
    </tr>
</table>

# JSON format

<table>
    <tr>
        <td>Cat</td>
        <td>Dog</td>
    </tr>
    <tr>
        <td>
             <pre><code>
                {
                    "race": {
                        "cat": 0.9998641014099121
                    },
                    "breed": {
                        "Persian": 0.28468120098114014,
                        "Birman": 0.2276051789522171,
                        "Bombay": 0.21091336011886597,
                        "Maine Coon": 0.11680876463651657,
                        "Ragdoll": 0.10637998580932617,
                        "British Shorthair": 0.026618897914886475,
                        "Siamese": 0.011353006586432457,
                        "Russian Blue": 0.005703413859009743,
                        "Bengal": 0.002855523955076933,
                        "Egyptian Mau": 0.002818610053509474,
                        "Abyssinian": 0.0024716269690543413,
                        "Sphynx": 0.0017903713742271066
                    }
                }
             </code></pre>
        </td>
        <td>
             <pre><code>
                {
                    "race": {
                        "dog": 0.9973898530006409
                    },
                    "breed": {
                        "Samoyed": 0.9874953627586365,
                        "Pomeranian": 0.0046917456202209,
                        "Great Pyrenees": 0.0012254887260496616,
                        "Shiba Inu": 0.001108054188080132,
                        "Keeshond": 0.000840301625430584,
                        "Japanese Chin": 0.0007169875898398459,
                        "Scottish Terrier": 0.0005516430246643722,
                        "Havanese": 0.0003970189718529582,
                        "Yorkshire Terrier": 0.0003374414809513837,
                        "Saint Bernard": 0.0002738220209721476,
                        "Boxer": 0.0002379642246523872,
                        "Beagle": 0.0002156079572159797,
                        "Staffordshire Bullterrier": 0.00021074802498333156,
                        "Wheaten Terrier": 0.00020982832938898355,
                        "Pug": 0.00019447039812803268,
                        "Leonberger": 0.00017463845142628998,
                        "English Setter": 0.00017107112216763198,
                        "Chihuahua": 0.00014615515829063952,
                        "English Cocker Spaniel": 0.00014038242807146162,
                        "American Pitbull terrier": 0.00013662634592037648,
                        "American Bulldog": 0.00012978893937543035,
                        "Newfoundland": 0.00011889539746334776,
                        "Miniature Pinscher": 0.00010632750490913168,
                        "German Shorthaired": 9.723301627673209e-05,
                        "Basset Hound": 7.232748612295836e-05
                    }
                }
            </code></pre>
        </td>
    </tr>
</table>

# Data sources

- [1] https://www.kaggle.com/datasets/zippyz/cats-and-dogs-breeds-classification-oxford-dataset
- [2] https://www.kaggle.com/datasets/samuelayman/cat-dataset
- [3] https://www.kaggle.com/datasets/crawford/cat-dataset/data?select=CAT_03
- [4] https://www.kaggle.com/datasets/aleemaparakatta/cats-and-dogs-mini-dataset