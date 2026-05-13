This fixture covers a branching conversation shape:

1. `request_1` starts conversation A with an assistant response made of three
   separate newline tokens (`198, 198, 198`) before `<|im_end|>`.
2. `request_2` extends conversation A.
3. `request_3` sends the exact same request JSON as `request_2`, but receives a
   different backend response.

The expected training output has two sequences. The first sequence contains
conversation A with the newline and blue responses. The second sequence shares
the stored prefix through the duplicated second request and then records the
alternate yellow response.

Although `request_2` and `request_3` have identical request JSON, their
expected backend input tokens are identical. Both requests replay the stored
three newline output tokens from the first response instead of retokenizing the
rendered request text into a single newline token.
