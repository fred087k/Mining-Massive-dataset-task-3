import folium
from length_resampling import *
from time_uniform_resampling import *
from zero_padding import *
from final_value_padding import *
from h3_grid_vector import *

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT = PROJECT_DIR / "csv" / "nari_trips.csv"

# NOTE: This code has been mostly AI-generated, and it merely serves as an utility-tool!
# It is not something we are submitting; merely to help us.

def main():
    df = pd.read_csv(INPUT, delimiter=',')
    
    # lav den oprindelige til sammenligning også.
        # lige nu kan zero-padding udgøre den "oprindelige" for hurtig sammenligning.
    
    trajectories_to_visualize = []
    trajectories_to_visualize.append(Length_resampling(10).vectorize(df[:4]))
    # trajectories_to_visualize.append(Time_uniform_resampling(10).vectorize2(df[:4]))
    # trajectories_to_visualize.append(Length)
    print(trajectories_to_visualize)
    visualize(trajectories_to_visualize)


def visualize(trajectories, output="../html/LENGTH2.html"):
    m = folium.Map(zoom_start=12)
    points = []

    for group in trajectories:
        for name, data in group:
            coords = [
                (float(data[i + 1]), float(data[i]))
                for i in range(0, len(data) - 2, 3)
            ]

            if not coords:
                continue

            folium.PolyLine(coords, tooltip=name).add_to(m)

            for i, (lat, lon) in enumerate(coords):
                folium.CircleMarker(
                    location=(lat, lon),
                    radius=4,
                    color="red",
                    fill=True,
                    fill_opacity=0.8,
                    tooltip=f"{name} - Point {i}"
                ).add_to(m)

            points.extend(coords)

    if points:
        m.fit_bounds(points)

    m.save(output)
    return m

if __name__ == "__main__":
    main()