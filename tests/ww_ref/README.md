# Reference for tests/test_wordwise.cpp

`wordwise_propagate.cpp` and `wordwise_propagate.hpp` are byte-identical copies
of `src/sha256/` in cadical-sha256 (https://github.com/nahiyan/cadical-sha256,
commit 7534d9e603c0c0a3152afd71fd10fb201d95f2f3; MIT licence, see below), the
solver of Alamgir, Nejati and Bright (2024):

    52e5dd2197a59cc587a23dc18ec8b87aaf71f508ac5308c3bbbdc77e855f3449  wordwise_propagate.cpp
    ccc47ca401a4567797b0e809cf4ff6f714381945f5f8b62e53d3562925fb1c37  wordwise_propagate.hpp

`sha256.hpp`, `types.hpp` and `util.hpp` are shims standing in for the upstream
headers of the same names; `util.hpp` carries the two helpers the file uses,
copied verbatim.  The test compiles the reference with assertions enabled.

cadical-sha256 is distributed under CaDiCaL's MIT licence: Copyright (c)
2016-2021 Armin Biere, Johannes Kepler University Linz; 2020-2021 Mathias
Fleury and Nils Froleyks; 2022-2023 Katalin Fazekas; 2021-2023 Armin Biere and
Mathias Fleury, University of Freiburg; 2023 Florian Pollitt.  Permission is
granted, free of charge, to deal in the Software without restriction, provided
the copyright and permission notices are included; the Software is provided
"as is", without warranty of any kind.
