from dataclasses import dataclass

from padic_nn.functions.digitwise import DigitwiseTFunction


@dataclass(frozen=True)
class DigitTNet:
    function: DigitwiseTFunction

    def __call__(self, vector, ring):
        return [self.function(vector, ring)]
