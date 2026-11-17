@testitem "Aqua quality checks" tags = [:quality] begin
    using Aqua
    Aqua.test_all(
        MultiscaleFilterBanks;
        persistent_tasks = false,  # system resource check can fail in constrained envs
    )
end

@testitem "ExplicitImports" tags = [:quality] begin
    using ExplicitImports
    # Public-ness is only known from Julia 1.11 (`Base.ispublic`); older versions
    # report every non-exported name as non-public.
    public_checks = VERSION >= v"1.11"
    # Loaded package extensions are checked too; they may use MultiscaleFilterBanks's internals.
    internal = public_checks ? Tuple(n for n in names(MultiscaleFilterBanks; all = true) if !Base.ispublic(MultiscaleFilterBanks, n)) : ()
    test_explicit_imports(
        MultiscaleFilterBanks;
        all_explicit_imports_are_public = public_checks ? (; ignore = internal) : false,
        all_qualified_accesses_are_public = public_checks ? (; ignore = (:promote_op, internal...)) : false,
    )
end

@testitem "Documentation doctests" tags = [:docs, :quality] begin
    using Documenter
    DocMeta.setdocmeta!(
        MultiscaleFilterBanks, :DocTestSetup,
        :(using MultiscaleFilterBanks, Random); recursive = true
    )
    doctest(MultiscaleFilterBanks; manual = false)
end
