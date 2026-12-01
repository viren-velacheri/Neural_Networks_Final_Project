# SuperTuxKart Ice Hockey AI

A vision-based agent that plays 2v2 ice hockey in SuperTuxKart. Each kart sees only its own camera image, predicts where the puck is, and uses a hand-built controller to attack or defend.

Final project for **Neural Networks** at UT Austin (December 2021), built with Pranav Akinepalli, Sameer Haniyur and Guy Allouche.

**[Watch the agent play](https://www.youtube.com/watch?v=OwvUudbfrVY)** · **[Read the writeup](Neural_Networks_Final_Project_Writeup.pdf)**

## How it works

1. **Puck detection:** A convolutional encoder-decoder (batch norm, convolution and ReLU blocks) predicts a heatmap of the puck's location in each frame. A spatial argmax picks the peak.
2. **Screen to world projection:** Because the puck stays on a flat ice surface, we invert the camera projection to turn its screen position into world coordinates. Both karts share that position, so only one needs to see the puck.
3. **Controller:** One kart attacks and one defends. The attacker chases an aim point on the line from the goal to the puck, which bends its path into a curve that pushes the puck toward the net.

## Training

- Collected about 40 GB of frames from more than 36 matches against the game's AI and the course staff's agents
- Labeled each frame with the true puck location
- Trained for up to 200 epochs, saving a checkpoint every epoch; the best model came from around epoch 40

## Results

- Scored consistently against the course staff's agents, typically 5 to 12 goals across 8 games
- Generated actions in about 10 to 15 ms per call, well under the 50 ms limit

## Code

| Path | Contents |
|---|---|
| `final/image_agent/` | Vision model, training code and the final agent (`player.py`) |
| `final/state_agent/` | Controller tested with the true game state |
| `final/grader/` | Course grader used to run matches locally |

## Tools

Python, PyTorch, SuperTuxKart (pystk)
