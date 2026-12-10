| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference |
| --- | --- | --- | --- | --- | --- |
| model-based | A | V1 | -0.333333 | -0.3333333333 | 0 |
| model-based | B | V1 | 0 | 0 | 0 |
| model-based | C | V1 | 0 | 0 | 0 |
| model-based | D | V1 | 0 | 0 | 0 |
| model-based | E | V1 | 0 | 0 | 0 |
| model-based | A | V2 | -0.333333 | -0.3333333333 | 0 |
| model-based | B | V2 | 0 | 0 | 0 |
| model-based | C | V2 | 0 | 0 | 0 |
| model-based | D | V2 | 0 | 0 | 0 |
| model-based | E | V2 | 0 | 0 | 0 |
| monte-carlo | A | count | 3 | 3 | 0 |
| monte-carlo | A | average | -0.333333 | -0.3333333333 | 0 |
| monte-carlo | B | count | 2 | 2 | 0 |
| monte-carlo | B | average | 0 | 0 | 0 |
| monte-carlo | C | count | 1 | 1 | 0 |
| monte-carlo | C | average | 0 | 0 | 0 |
| monte-carlo | D | count | 1 | 1 | 0 |
| monte-carlo | D | average | 0 | 0 | 0 |
| monte-carlo | E | count | 1 | 1 | 0 |
| monte-carlo | E | average | 0 | 0 | 0 |
| TD(0) | A | pass 1, update 1 | 0 | 0 | 0 |
| TD(0) | B | pass 1, update 2 | 0.1 | 0.1 | 0 |
| TD(0) | A | pass 1, update 3 | -0.1 | -0.1 | 0 |
| TD(0) | C | pass 1, update 4 | 0 | 0 | 0 |
| TD(0) | D | pass 1, update 5 | 0 | 0 | 0 |
| TD(0) | E | pass 1, update 6 | 0 | 0 | 0 |
| TD(0) | A | pass 1, update 7 | -0.08 | -0.08 | 0 |
| TD(0) | B | pass 1, update 8 | -0.01 | -0.01 | -8.7e-18 |
| TD(0) | A | pass 2, update 9 | -0.073 | -0.073 | -1.4e-17 |
| TD(0) | B | pass 2, update 10 | 0.091 | 0.091 | 0 |
| TD(0) | A | pass 2, update 11 | -0.1657 | -0.1657 | -2.8e-17 |
| TD(0) | C | pass 2, update 12 | 0 | 0 | 0 |
| TD(0) | D | pass 2, update 13 | 0 | 0 | 0 |
| TD(0) | E | pass 2, update 14 | 0 | 0 | 0 |
| TD(0) | A | pass 2, update 15 | -0.14003 | -0.14003 | -2.8e-17 |
| TD(0) | B | pass 2, update 16 | -0.0181 | -0.0181 | -3.5e-18 |
| Q-learning | (A,hit) | pass 1, update 1 | 0 | 0 | 0 |
| Q-learning | (B,stick) | pass 1, update 2 | 0.1 | 0.1 | 0 |
| Q-learning | (A,hit) | pass 1, update 3 | -0.1 | -0.1 | 0 |
| Q-learning | (C,hit) | pass 1, update 4 | 0 | 0 | 0 |
| Q-learning | (D,hit) | pass 1, update 5 | 0 | 0 | 0 |
| Q-learning | (E,stick) | pass 1, update 6 | 0 | 0 | 0 |
| Q-learning | (A,hit) | pass 1, update 7 | -0.08 | -0.08 | 0 |
| Q-learning | (B,stick) | pass 1, update 8 | -0.01 | -0.01 | -8.7e-18 |
| Q-learning | (A,hit) | pass 2, update 9 | -0.072 | -0.072 | -1.4e-17 |
| Q-learning | (B,stick) | pass 2, update 10 | 0.091 | 0.091 | 0 |
| Q-learning | (A,hit) | pass 2, update 11 | -0.1648 | -0.1648 | 0 |
| Q-learning | (C,hit) | pass 2, update 12 | 0 | 0 | 0 |
| Q-learning | (D,hit) | pass 2, update 13 | 0 | 0 | 0 |
| Q-learning | (E,stick) | pass 2, update 14 | 0 | 0 | 0 |
| Q-learning | (A,hit) | pass 2, update 15 | -0.13922 | -0.13922 | 0 |
| Q-learning | (B,stick) | pass 2, update 16 | -0.0181 | -0.0181 | -3.5e-18 |

Largest absolute difference: 2.78e-17 over 52 compared values.
