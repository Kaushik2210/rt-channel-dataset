# Can a radio signal tell you where you are?

When a phone talks to a base station, the signal does not travel in one straight
line. It bounces off walls and passes through things, and several copies arrive
at slightly different times. The mix of copies depends on where you are
standing. So in principle, the mix is a fingerprint of your location.

I wanted to try that, and I had no radio equipment. So I simulated a city.

## Building the data

NVIDIA's Sionna RT can trace radio waves through a 3D scene the way a game
engine traces light. I used its model of central Munich, put one base station
with eight antennas on a rooftop, and dropped 10,000 receivers into the streets.
For each one I saved the channel (what the city does to the signal at 256
frequencies) and the answers: where the receiver is, and whether it can see the
antenna directly.

![Signal strength, line of sight and data split on a map of the receivers](../results/munich.png)

The map is a good first check. The open square lights up as "line of sight", and
the streets behind buildings are weaker.

## The result

A small neural network, given only the channel, guesses the receiver's position
with a median error of **6.7 metres** in parts of the map it never trained on.
Always guessing the middle of the map would be off by 92 metres. It also tells
whether the antenna is directly visible 98.5% of the time.

## Two ways I could have fooled myself

**Splitting the data randomly.** The usual approach is to shuffle all samples
into training and test sets. But two receivers two metres apart see almost the
same channel, so the model gets tested on near-copies of what it studied. With a
random split the error dropped to 5.0 metres. That number looks better and means
less. I split by 20 metre blocks instead.

**Forgetting what the model can see.** My channels included the exact travel
time of the signal, which is basically a distance measurement. When I removed
it, the error doubled to 13.7 metres. A real phone is usually not synchronised
well enough to know that time, so 13.7 is the fairer number to quote.

## What this doesn't show

This is a simulation of one square with one antenna and nothing moving. I turned
diffraction off, so signals can't bend around corners, and I dropped spots that
no signal reached. I have not compared any of it with real measurements, and I
would expect real-world results to be worse.

## Try it

The code, including the data generator and a PyTorch loader, is at
https://github.com/Kaushik2210/rt-channel-dataset. It runs on a laptop without a
GPU; generating all 10,000 samples took about 19 minutes.
