"""Compatibility exports; renderer implementations live in vaxim.visualization."""
from vaxim.visualization.images import (
    tint_picture
)
from vaxim.visualization.placement_plots import (
    generate_pareto_frontier_plot,
    generate_split_triangle_tradeoff_plots,
    generate_split_triangle_priority_plot,
    generate_split_triangle_radius_tradeoff_plot,
    generate_split_triangle_all_van_radius_tradeoff_plot,
    write_all_van_access_frontier
)
from vaxim.visualization.placement_maps import (
    generate_optimizer_map,
    generate_all_optimizer_maps,
    generate_optimizer_slider_map,
    _write_epsilon_triangle_map_html,
    generate_epsilon_triangle_map,
    generate_optimizer_visualizations,
    generate_split_fleet_slider_map
)
from vaxim.visualization.uptake_maps import (
    generate_abm_uptake_map,
    generate_straight_line_mobility_webgl_map
)
from vaxim.visualization.route_maps import (
    generate_vaccination_route_map,
    relabel_existing_route_map
)
from vaxim.visualization.mobility_plots import (
    generate_nhts_mobility_validation
)

__all__ = ['tint_picture', 'generate_optimizer_map', 'generate_pareto_frontier_plot', 'generate_split_triangle_tradeoff_plots', 'generate_split_triangle_priority_plot', 'generate_split_triangle_radius_tradeoff_plot', 'generate_split_triangle_all_van_radius_tradeoff_plot', 'write_all_van_access_frontier', 'generate_all_optimizer_maps', 'generate_optimizer_slider_map', 'generate_epsilon_triangle_map', 'generate_optimizer_visualizations', 'generate_split_fleet_slider_map', 'generate_abm_uptake_map', 'generate_straight_line_mobility_webgl_map', 'generate_vaccination_route_map', 'relabel_existing_route_map', 'generate_nhts_mobility_validation']
