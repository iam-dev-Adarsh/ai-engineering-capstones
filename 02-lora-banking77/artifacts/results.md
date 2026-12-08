# Banking77 LoRA experiment

Model: `Qwen/Qwen2.5-0.5B-Instruct`

## Test results

| Setup | Exact-match accuracy | Prompt tokens/request (mean) | Adapter size on disk |
|---|---:|---:|---:|
| Bare prompt | 38/200 (19.00%) | 541.2 | n/a |
| Five-shot prompt | 74/200 (37.00%) | 659.2 | n/a |
| LoRA adapter | 146/200 (73.00%) | 541.2 | 12.98 MiB |

Adapter ahead of the best prompt on the test set: **PASS**.
Prompt-token count is the mean number of tokens in the serialized input for each of the same 200 test messages. Adapter size includes the saved adapter directory, not the base model.

## Checkpoint selection (validation only)

| Epoch | Validation loss | Validation exact-match | Checkpoint |
|---:|---:|---:|---|
| 1 | 0.2563 | 118/200 (59.00%) | `checkpoints\checkpoint-250` |
| 2 | 0.1913 | 136/200 (68.00%) | `checkpoints\checkpoint-500` |
| 3 | 0.1765 | 148/200 (74.00%) | `checkpoints\checkpoint-750` |

The selected checkpoint is the one with the highest validation exact-match accuracy; the test set was not used for checkpoint selection.

## General-question spot check

| Question | Base model | LoRA adapter |
|---|---|---|
| Explain in simple terms how a solar eclipse happens. | A solar eclipse occurs when the Moon passes between the Sun and Earth, casting its shadow on the Earth's surface. Here’s a simplified explanation:  1. **Sunlight Reflection**: The  | A solar eclipse occurs when the moon passes between the Earth and the sun, blocking part or all of the sun's light from reaching the Earth. Here’s a simplified explanation:  1. The |
| Write a short haiku about a rainy afternoon. | Raindrops fall, Softly on the wet earth, Day turns to night. | Raindrops fall, Softly on the earth below, Peace in the stillness. |
| What are three useful habits for staying organized at school or work? | Three useful habits for staying organized at school or work include:  1. **Prioritization**: Organizing tasks based on importance and urgency can help you focus your time more effe | Three useful habits for staying organized at school or work include:  1. Prioritizing tasks: Learning to prioritize your tasks based on importance and urgency can help you manage y |
| In Python, what is the difference between a list and a tuple? | In Python, both lists and tuples are used to store collections of items, but they have some key differences:  1. **List**:    - A list is an ordered collection of elements that can | In Python, a list (also known as an array) is a collection of items that can be accessed by index or position. Lists are mutable, meaning you can change their contents after they a |
| How do a bicycle's gears help when riding uphill? | When riding uphill, the gears in a bicycle help by increasing the speed at which you can pedal. The gear ratio is determined by the size of the teeth on each wheel, with larger whe | When you pedal up a hill, the chain moves faster at higher speeds, which increases the force required to turn the pedals. This is where the bicycle's gears come in handy. The large |

The general-question comparison is qualitative, not an additional accuracy score.
