use proc_macro2::{Ident, TokenStream};
use quote::quote;
use syn::{
    parse_macro_input, AttrStyle, Attribute, Data, DeriveInput, Expr, Fields, Index, LitStr, Type,
    TypeGenerics, TypePath,
};

/// Derive the `H5Type` trait for structs and enums.
///
/// # Structs
///
/// Structs must have `#[repr(C)]`, `#[repr(packed)]`, or `#[repr(transparent)]`.
/// Each field must implement `H5Type`.
///
/// ```ignore
/// #[derive(Copy, Clone, H5Type)]
/// #[repr(C)]
/// struct Point {
///     x: f64,
///     y: f64,
///     label: i32,
/// }
/// ```
///
/// Fields can be renamed with `#[hdf5(rename = "name")]`.
///
/// # Enums
///
/// Enums must have an explicit integer repr and all variants must be unit variants
/// with explicit discriminants.
///
/// ```ignore
/// #[derive(Copy, Clone, H5Type)]
/// #[repr(u8)]
/// enum Color {
///     Red = 0,
///     Green = 1,
///     Blue = 2,
/// }
/// ```
#[proc_macro_derive(H5Type, attributes(hdf5))]
pub fn derive_h5type(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let name = &input.ident;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();
    let body = match impl_trait(name, &input.data, &input.attrs, &ty_generics) {
        Ok(body) => body,
        Err(err) => return proc_macro::TokenStream::from(err.to_compile_error()),
    };
    let expanded = quote! {
        #[automatically_derived]
        #[allow(unused_variables)]
        unsafe impl #impl_generics ::hdf5_pure_rust::H5Type for #name #ty_generics #where_clause {
            #[inline]
            fn type_size() -> usize {
                ::std::mem::size_of::<#name #ty_generics>()
            }

            #body
        }
    };

    proc_macro::TokenStream::from(expanded)
}

fn impl_trait(
    ty: &Ident,
    data: &Data,
    attrs: &[Attribute],
    ty_generics: &TypeGenerics,
) -> syn::Result<TokenStream> {
    match *data {
        Data::Struct(ref data) => impl_struct(ty, data, attrs, ty_generics),
        Data::Enum(ref data) => impl_enum(ty, data, attrs),
        Data::Union(_) => Err(syn::Error::new_spanned(
            ty,
            "cannot derive `H5Type` for unions",
        )),
    }
}

fn impl_struct(
    ty: &Ident,
    data: &syn::DataStruct,
    attrs: &[Attribute],
    ty_generics: &TypeGenerics,
) -> syn::Result<TokenStream> {
    match data.fields {
        Fields::Unit => Err(syn::Error::new_spanned(
            ty,
            "cannot derive `H5Type` for unit structs",
        )),
        Fields::Named(ref fields) => {
            let fields: Vec<_> = fields
                .named
                .iter()
                .filter(|f| !is_phantom_data(&f.ty))
                .collect();
            if fields.is_empty() {
                return Err(syn::Error::new_spanned(
                    ty,
                    "cannot derive `H5Type` for empty structs",
                ));
            }

            let Some(repr) = find_repr(attrs, &["C", "packed", "transparent"]) else {
                return Err(syn::Error::new_spanned(
                    ty,
                    "`H5Type` requires #[repr(C)], #[repr(packed)], or #[repr(transparent)] for structs",
                ));
            };

            if repr == "transparent" {
                if fields.len() != 1 {
                    return Err(syn::Error::new_spanned(
                        ty,
                        "#[repr(transparent)] requires exactly one non-PhantomData field",
                    ));
                }
                let inner_ty = &fields[0].ty;
                return Ok(quote! {
                    fn has_padding() -> bool {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::has_padding()
                    }
                    fn requires_validation() -> bool {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::requires_validation()
                    }
                    fn primitive_type() -> Option<::hdf5_pure_rust::hl::types::PrimitiveType> {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::primitive_type()
                    }
                    fn validate_bytes(bytes: &[u8]) -> ::hdf5_pure_rust::Result<()> {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::validate_bytes(bytes)
                    }
                    fn visit_compound_fields<F>(visitor: F) -> Option<()>
                    where
                        F: FnMut(::hdf5_pure_rust::hl::types::FieldDescriptor),
                    {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::visit_compound_fields(visitor)
                    }
                    fn compound_fields_into(out: &mut Vec<::hdf5_pure_rust::hl::types::FieldDescriptor>) -> Option<()> {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::compound_fields_into(out)
                    }
                    fn visit_enum_members<F>(visitor: F) -> Option<()>
                    where
                        F: FnMut(&str, u64),
                    {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::visit_enum_members(visitor)
                    }
                    fn enum_members_into(out: &mut Vec<(String, u64)>) -> Option<()> {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::enum_members_into(out)
                    }
                    fn enum_base_type() -> Option<(bool, usize)> {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::enum_base_type()
                    }
                    fn enum_members_u64_into(out: &mut Vec<(String, u64)>) -> Option<()> {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::enum_members_u64_into(out)
                    }
                });
            }

            let field_names: Vec<String> = fields
                .iter()
                .map(|f| {
                    Ok(find_hdf5_rename(&f.attrs)?
                        .unwrap_or_else(|| f.ident.as_ref().unwrap().to_string()))
                })
                .collect::<syn::Result<_>>()?;
            let field_idents: Vec<_> = fields.iter().map(|f| f.ident.clone().unwrap()).collect();
            let field_types: Vec<_> = fields.iter().map(|f| &f.ty).collect();
            let field_idents_for_padding = field_idents.clone();
            let field_types_for_padding = field_types.clone();
            let field_idents_for_validation = field_idents.clone();
            let field_types_for_validation = field_types.clone();

            Ok(quote! {
                fn has_padding() -> bool {
                    let mut cursor = 0usize;
                    let mut padded = false;
                    #(
                        let offset = ::std::mem::offset_of!(#ty #ty_generics, #field_idents_for_padding);
                        padded |= offset != cursor;
                        cursor = offset + <#field_types_for_padding as ::hdf5_pure_rust::H5Type>::type_size();
                        padded |= <#field_types_for_padding as ::hdf5_pure_rust::H5Type>::has_padding();
                    )*
                    padded || cursor != ::std::mem::size_of::<#ty #ty_generics>()
                }
                fn requires_validation() -> bool {
                    false #(|| <#field_types_for_validation as ::hdf5_pure_rust::H5Type>::requires_validation())*
                }
                fn validate_bytes(bytes: &[u8]) -> ::hdf5_pure_rust::Result<()> {
                    if bytes.len() != ::std::mem::size_of::<#ty #ty_generics>() {
                        return Err(::hdf5_pure_rust::Error::InvalidFormat(format!(
                            "byte count {} does not match element size {}",
                            bytes.len(),
                            ::std::mem::size_of::<#ty #ty_generics>()
                        )));
                    }
                    #(
                        let offset = ::std::mem::offset_of!(#ty #ty_generics, #field_idents_for_validation);
                        let size = <#field_types_for_validation as ::hdf5_pure_rust::H5Type>::type_size();
                        <#field_types_for_validation as ::hdf5_pure_rust::H5Type>::validate_bytes(
                            &bytes[offset..offset + size],
                        )?;
                    )*
                    Ok(())
                }
                fn compound_fields_into(out: &mut Vec<::hdf5_pure_rust::hl::types::FieldDescriptor>) -> Option<()> {
                    out.clear();
                    let origin = ::std::mem::MaybeUninit::<#ty #ty_generics>::uninit();
                    let origin_ptr = origin.as_ptr();
                    #(
                        out.push(::hdf5_pure_rust::hl::types::FieldDescriptor {
                            name: #field_names.to_string(),
                            offset: unsafe {
                                ::std::ptr::addr_of!((*origin_ptr).#field_idents).cast::<u8>()
                                    .offset_from(origin_ptr.cast()) as usize
                            },
                            size: <#field_types as ::hdf5_pure_rust::H5Type>::type_size(),
                            type_class: {
                                let type_class = match ::hdf5_pure_rust::hl::types::type_class_for::<#field_types>() {
                                    Some(type_class) => type_class,
                                    None => {
                                        out.clear();
                                        return None;
                                    }
                                };
                                type_class
                            },
                        });
                    )*
                    Some(())
                }
                fn visit_compound_fields<F>(mut visitor: F) -> Option<()>
                where
                    F: FnMut(::hdf5_pure_rust::hl::types::FieldDescriptor),
                {
                    let origin = ::std::mem::MaybeUninit::<#ty #ty_generics>::uninit();
                    let origin_ptr = origin.as_ptr();
                    #(
                        visitor(::hdf5_pure_rust::hl::types::FieldDescriptor {
                            name: #field_names.to_string(),
                            offset: unsafe {
                                ::std::ptr::addr_of!((*origin_ptr).#field_idents).cast::<u8>()
                                    .offset_from(origin_ptr.cast()) as usize
                            },
                            size: <#field_types as ::hdf5_pure_rust::H5Type>::type_size(),
                            type_class: {
                                let type_class = ::hdf5_pure_rust::hl::types::type_class_for::<#field_types>()?;
                                type_class
                            },
                        });
                    )*
                    Some(())
                }
            })
        }
        Fields::Unnamed(ref fields) => {
            let fields: Vec<_> = fields
                .unnamed
                .iter()
                .enumerate()
                .filter(|(_, f)| !is_phantom_data(&f.ty))
                .collect();
            if fields.is_empty() {
                return Err(syn::Error::new_spanned(
                    ty,
                    "cannot derive `H5Type` for empty tuple structs",
                ));
            }

            let Some(repr) = find_repr(attrs, &["C", "packed", "transparent"]) else {
                return Err(syn::Error::new_spanned(
                    ty,
                    "`H5Type` requires #[repr(C)], #[repr(packed)], or #[repr(transparent)] for tuple structs",
                ));
            };

            if repr == "transparent" {
                if fields.len() != 1 {
                    return Err(syn::Error::new_spanned(
                        ty,
                        "#[repr(transparent)] requires exactly one non-PhantomData field",
                    ));
                }
                let inner_ty = &fields[0].1.ty;
                return Ok(quote! {
                    fn has_padding() -> bool {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::has_padding()
                    }
                    fn requires_validation() -> bool {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::requires_validation()
                    }
                    fn primitive_type() -> Option<::hdf5_pure_rust::hl::types::PrimitiveType> {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::primitive_type()
                    }
                    fn validate_bytes(bytes: &[u8]) -> ::hdf5_pure_rust::Result<()> {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::validate_bytes(bytes)
                    }
                    fn visit_compound_fields<F>(visitor: F) -> Option<()>
                    where
                        F: FnMut(::hdf5_pure_rust::hl::types::FieldDescriptor),
                    {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::visit_compound_fields(visitor)
                    }
                    fn compound_fields_into(out: &mut Vec<::hdf5_pure_rust::hl::types::FieldDescriptor>) -> Option<()> {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::compound_fields_into(out)
                    }
                    fn visit_enum_members<F>(visitor: F) -> Option<()>
                    where
                        F: FnMut(&str, u64),
                    {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::visit_enum_members(visitor)
                    }
                    fn enum_members_into(out: &mut Vec<(String, u64)>) -> Option<()> {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::enum_members_into(out)
                    }
                    fn enum_base_type() -> Option<(bool, usize)> {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::enum_base_type()
                    }
                    fn enum_members_u64_into(out: &mut Vec<(String, u64)>) -> Option<()> {
                        <#inner_ty as ::hdf5_pure_rust::H5Type>::enum_members_u64_into(out)
                    }
                });
            }

            let field_names: Vec<String> = fields
                .iter()
                .enumerate()
                .map(|(n, (_, f))| Ok(find_hdf5_rename(&f.attrs)?.unwrap_or_else(|| n.to_string())))
                .collect::<syn::Result<_>>()?;
            let field_indices: Vec<Index> = fields.iter().map(|(i, _)| Index::from(*i)).collect();
            let field_types: Vec<_> = fields.iter().map(|(_, f)| &f.ty).collect();
            let field_indices_for_padding = field_indices.clone();
            let field_types_for_padding = field_types.clone();
            let field_indices_for_validation = field_indices.clone();
            let field_types_for_validation = field_types.clone();

            Ok(quote! {
                fn has_padding() -> bool {
                    let mut cursor = 0usize;
                    let mut padded = false;
                    #(
                        let offset = ::std::mem::offset_of!(#ty #ty_generics, #field_indices_for_padding);
                        padded |= offset != cursor;
                        cursor = offset + <#field_types_for_padding as ::hdf5_pure_rust::H5Type>::type_size();
                        padded |= <#field_types_for_padding as ::hdf5_pure_rust::H5Type>::has_padding();
                    )*
                    padded || cursor != ::std::mem::size_of::<#ty #ty_generics>()
                }
                fn requires_validation() -> bool {
                    false #(|| <#field_types_for_validation as ::hdf5_pure_rust::H5Type>::requires_validation())*
                }
                fn validate_bytes(bytes: &[u8]) -> ::hdf5_pure_rust::Result<()> {
                    if bytes.len() != ::std::mem::size_of::<#ty #ty_generics>() {
                        return Err(::hdf5_pure_rust::Error::InvalidFormat(format!(
                            "byte count {} does not match element size {}",
                            bytes.len(),
                            ::std::mem::size_of::<#ty #ty_generics>()
                        )));
                    }
                    #(
                        let offset = ::std::mem::offset_of!(#ty #ty_generics, #field_indices_for_validation);
                        let size = <#field_types_for_validation as ::hdf5_pure_rust::H5Type>::type_size();
                        <#field_types_for_validation as ::hdf5_pure_rust::H5Type>::validate_bytes(
                            &bytes[offset..offset + size],
                        )?;
                    )*
                    Ok(())
                }
                fn compound_fields_into(out: &mut Vec<::hdf5_pure_rust::hl::types::FieldDescriptor>) -> Option<()> {
                    out.clear();
                    let origin = ::std::mem::MaybeUninit::<#ty #ty_generics>::uninit();
                    let origin_ptr = origin.as_ptr();
                    #(
                        out.push(::hdf5_pure_rust::hl::types::FieldDescriptor {
                            name: #field_names.to_string(),
                            offset: unsafe {
                                ::std::ptr::addr_of!((*origin_ptr).#field_indices).cast::<u8>()
                                    .offset_from(origin_ptr.cast()) as usize
                            },
                            size: <#field_types as ::hdf5_pure_rust::H5Type>::type_size(),
                            type_class: {
                                let type_class = match ::hdf5_pure_rust::hl::types::type_class_for::<#field_types>() {
                                    Some(type_class) => type_class,
                                    None => {
                                        out.clear();
                                        return None;
                                    }
                                };
                                type_class
                            },
                        });
                    )*
                    Some(())
                }
                fn visit_compound_fields<F>(mut visitor: F) -> Option<()>
                where
                    F: FnMut(::hdf5_pure_rust::hl::types::FieldDescriptor),
                {
                    let origin = ::std::mem::MaybeUninit::<#ty #ty_generics>::uninit();
                    let origin_ptr = origin.as_ptr();
                    #(
                        visitor(::hdf5_pure_rust::hl::types::FieldDescriptor {
                            name: #field_names.to_string(),
                            offset: unsafe {
                                ::std::ptr::addr_of!((*origin_ptr).#field_indices).cast::<u8>()
                                    .offset_from(origin_ptr.cast()) as usize
                            },
                            size: <#field_types as ::hdf5_pure_rust::H5Type>::type_size(),
                            type_class: {
                                let type_class = ::hdf5_pure_rust::hl::types::type_class_for::<#field_types>()?;
                                type_class
                            },
                        });
                    )*
                    Some(())
                }
            })
        }
    }
}

fn impl_enum(ty: &Ident, data: &syn::DataEnum, attrs: &[Attribute]) -> syn::Result<TokenStream> {
    let variants = &data.variants;

    if variants
        .iter()
        .any(|v| v.fields != Fields::Unit || v.discriminant.is_none())
    {
        return Err(syn::Error::new_spanned(
            ty,
            "`H5Type` can only be derived for enums with scalar discriminants",
        ));
    }
    if variants.is_empty() {
        return Err(syn::Error::new_spanned(
            ty,
            "cannot derive `H5Type` for empty enums",
        ));
    }

    let enum_reprs = &[
        "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "isize", "usize",
    ];
    let Some(repr) = find_repr(attrs, enum_reprs) else {
        return Err(syn::Error::new_spanned(
            ty,
            "`H5Type` requires explicit integer repr for enums",
        ));
    };

    let names: Vec<String> = variants
        .iter()
        .map(|v| Ok(find_hdf5_rename(&v.attrs)?.unwrap_or_else(|| v.ident.to_string())))
        .collect::<syn::Result<_>>()?;
    let values: Vec<&Expr> = variants
        .iter()
        .map(|v| &v.discriminant.as_ref().unwrap().1)
        .collect();
    let repr_iter_u64 = std::iter::repeat(&repr);
    let repr_iter_visit = std::iter::repeat(&repr);
    let repr_iter_into = std::iter::repeat(&repr);
    let repr_validate = &repr;
    let values_for_validation = values.clone();
    let repr_string = repr.to_string();
    let repr_signed = matches!(repr_string.as_str(), "i8" | "i16" | "i32" | "i64" | "isize");

    Ok(quote! {
        fn requires_validation() -> bool {
            true
        }
        fn validate_bytes(bytes: &[u8]) -> ::hdf5_pure_rust::Result<()> {
            const SIZE: usize = ::std::mem::size_of::<#repr_validate>();
            if bytes.len() != SIZE {
                return Err(::hdf5_pure_rust::Error::InvalidFormat(format!(
                    "byte count {} does not match enum size {}",
                    bytes.len(),
                    SIZE
                )));
            }
            let mut raw = [0u8; SIZE];
            raw.copy_from_slice(bytes);
            let value = <#repr_validate>::from_ne_bytes(raw);
            if false #(|| value == (#values_for_validation) as #repr_validate)* {
                Ok(())
            } else {
                Err(::hdf5_pure_rust::Error::InvalidFormat(
                    "enum value does not match any declared variant".into(),
                ))
            }
        }
        fn visit_enum_members<F>(mut visitor: F) -> Option<()>
        where
            F: FnMut(&str, u64),
        {
            #(
                let raw = (#values) as #repr_iter_visit as u64;
                let bits = ::std::mem::size_of::<#repr_iter_visit>() * 8;
                let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
                visitor(#names, raw & mask);
            )*
            Some(())
        }
        fn enum_members_into(out: &mut Vec<(String, u64)>) -> Option<()> {
            out.clear();
            #(
                let raw = (#values) as #repr_iter_into as u64;
                let bits = ::std::mem::size_of::<#repr_iter_into>() * 8;
                let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
                out.push((#names.to_string(), raw & mask));
            )*
            Some(())
        }
        fn enum_base_type() -> Option<(bool, usize)> {
            Some((#repr_signed, ::std::mem::size_of::<#repr_validate>()))
        }
        fn enum_members_u64_into(out: &mut Vec<(String, u64)>) -> Option<()> {
            out.clear();
            #(
                let raw = (#values) as #repr_iter_u64 as u64;
                let bits = ::std::mem::size_of::<#repr_iter_u64>() * 8;
                let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
                out.push((#names.to_string(), raw & mask));
            )*
            Some(())
        }
    })
}

fn is_phantom_data(ty: &Type) -> bool {
    match *ty {
        Type::Path(TypePath {
            qself: None,
            ref path,
        }) => path
            .segments
            .iter()
            .last()
            .is_some_and(|x| x.ident == "PhantomData"),
        _ => false,
    }
}

fn find_repr(attrs: &[Attribute], expected: &[&str]) -> Option<Ident> {
    let mut repr = None;
    for attr in attrs {
        if attr.style != AttrStyle::Outer || !attr.path().is_ident("repr") {
            continue;
        }
        let _ = attr.parse_nested_meta(|meta| {
            if expected.iter().any(|s| meta.path.is_ident(s)) {
                repr = meta.path.get_ident().cloned();
            }
            Ok(())
        });
    }
    repr
}

/// Read `#[hdf5(rename = "...")]`. An empty name is a compile error, as
/// libhdf5 refuses empty compound member names (`H5Tinsert`, "no member
/// name") and enum member names (`H5Tenum_insert`, "no name specified").
fn find_hdf5_rename(attrs: &[Attribute]) -> syn::Result<Option<String>> {
    let mut rename: Option<LitStr> = None;
    let Some(attr) = attrs.iter().find(|a| a.path().is_ident("hdf5")) else {
        return Ok(None);
    };
    let _ = attr.parse_nested_meta(|meta| {
        if meta.path.is_ident("rename") && rename.is_none() {
            rename = Some(meta.value()?.parse::<LitStr>()?);
        }
        Ok(())
    });
    match rename {
        Some(lit) if lit.value().is_empty() => Err(syn::Error::new_spanned(
            lit,
            "HDF5 member names must not be empty",
        )),
        Some(lit) => Ok(Some(lit.value())),
        None => Ok(None),
    }
}
