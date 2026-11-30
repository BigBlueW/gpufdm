// Ground truth for tests/test_geodesic.py: JSBSim 1.3.1's own GeographicLib, called the way FGLocation::GetDistanceTo /
// GetHeadingTo call it (Geodesic(a, f).Inverse(lat1, lon1, lat2, lon2, s12, azi1, azi2), angles in degrees).
// usage: inverse_ref A F < in.bin > out.bin ; in = N records of 4 doubles, out = N records of 3 doubles (s12, azi1, azi2)
#include <GeographicLib/Geodesic.hpp>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
  double a = atof(argv[1]), f = atof(argv[2]);
  GeographicLib::Geodesic geod(a, f);
  double in[4], out[3];
  while (fread(in, sizeof(double), 4, stdin) == 4) {
    geod.Inverse(in[0], in[1], in[2], in[3], out[0], out[1], out[2]);
    fwrite(out, sizeof(double), 3, stdout);
  }
  return 0;
}
