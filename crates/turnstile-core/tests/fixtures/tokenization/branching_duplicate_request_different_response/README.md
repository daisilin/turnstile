This fixture covers a branching conversation shape:

1. `request_1` starts conversation A with an assistant response made of three
   separate newline tokens (`198, 198, 198`) before `<|im_end|>`.
2. `request_2` extends conversation A.
3. `request_3` sends the exact same request JSON as `request_2`, but receives a
   different backend response.

The expected training output has two sequences. The first sequence contains
conversation A with both responses. The second sequence starts conversation B
from the duplicated second request and records only the alternate response as
supervised output.

Although `request_2` and `request_3` have identical request JSON, their
expected backend input tokens differ. `request_2` replays the stored three
newline output tokens from conversation A, while `request_3` starts conversation
B and retokenizes the rendered request text.
